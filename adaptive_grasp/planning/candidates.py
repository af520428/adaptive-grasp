# -*- coding: utf-8 -*-
"""候选路径生成（两阶段结构化）：接近段(起点→物体) × 搬运段(物体→目标)。

每段给出一组「结构不同」的稀疏变体（A* 简化直连 + 障碍左右翼绕行），
组合成多条完整候选，交给世界模型预测验证——这是 M2「固定骨架二选一」的推广。
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from ..envs.grasp2d import Grasp2DEnv, Task

GRID = 64  # 栅格分辨率


@dataclass
class Candidate:
    waypoints: np.ndarray        # (K,2) 稀疏路标点
    name: str                    # 结构标签（进入技能图做节点对齐）
    meta: dict


# ---------------------------------------------------------------- 栅格 A*
def _occupancy(task: Task, res: int = GRID, margin=None) -> np.ndarray:
    # 膨胀边距 = 最宽携带物/夹爪 + 安全余量（2D: 0.10+0.05=0.15）
    if margin is None:
        margin = max(task.obj_r, task.gripper_r) + task.max_step * 0.625
    (lox, loy), (hix, hiy) = task.bounds
    occ = np.zeros((res, res), bool)
    for (cx, cy, r) in task.obstacles:
        for i in range(res):
            for j in range(res):
                x = lox + i / (res - 1) * (hix - lox)
                y = loy + j / (res - 1) * (hiy - loy)
                if (x - cx) ** 2 + (y - cy) ** 2 < (r + margin) ** 2:
                    occ[i, j] = True
    return occ


def _astar(occ: np.ndarray, start_ij, goal_ij):
    res = occ.shape[0]
    NBR = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    start_ij = tuple(np.clip(start_ij, 0, res - 1))
    goal_ij = tuple(np.clip(goal_ij, 0, res - 1))
    if occ[start_ij] or occ[goal_ij]:
        return None
    pq = [(0.0, start_ij)]
    g = {start_ij: 0.0}
    parent = {}
    while pq:
        _, cur = heapq.heappop(pq)
        if cur == goal_ij:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            path.reverse()
            return np.array(path, float)
        for d in NBR:
            nxt = (cur[0] + d[0], cur[1] + d[1])
            if not (0 <= nxt[0] < res and 0 <= nxt[1] < res) or occ[nxt]:
                continue
            step = 1.414 if d[0] and d[1] else 1.0
            ng = g[cur] + step
            if ng < g.get(nxt, 1e18):
                g[nxt] = ng
                parent[nxt] = cur
                h = np.hypot(nxt[0] - goal_ij[0], nxt[1] - goal_ij[1])
                heapq.heappush(pq, (ng + 1.5 * h, nxt))
    return None


def _free_cell(occ: np.ndarray, ij):
    """BFS 找最近空闲栅格（端点落在膨胀障碍内时用）。"""
    from collections import deque
    res = occ.shape[0]
    ij = tuple(np.clip(ij, 0, res - 1))
    if not occ[ij]:
        return ij
    seen = {ij}
    q = deque([ij])
    while q:
        cur = q.popleft()
        for d in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            nxt = (cur[0] + d[0], cur[1] + d[1])
            if 0 <= nxt[0] < res and 0 <= nxt[1] < res and nxt not in seen:
                if not occ[nxt]:
                    return nxt
                seen.add(nxt)
                q.append(nxt)
    return ij


def _xy_to_ij(p, task: Task, res=GRID):
    (lox, loy), (hix, hiy) = task.bounds
    return (int(round((p[0] - lox) / (hix - lox) * (res - 1))),
            int(round((p[1] - loy) / (hiy - loy) * (res - 1))))


def _ij_to_xy(ij, task: Task, res=GRID):
    (lox, loy), (hix, hiy) = task.bounds
    return np.array([lox + ij[0] / (res - 1) * (hix - lox),
                     loy + ij[1] / (res - 1) * (hiy - loy)])


def _clip_bounds(p, task: Task):
    (lox, loy), (hix, hiy) = task.bounds
    return np.clip(p, [lox + 0.02 * (hix - lox), loy + 0.02 * (hiy - loy)],
                   [hix - 0.02 * (hix - lox), hiy - 0.02 * (hiy - loy)])


# ---------------------------------------------------------------- 折线简化
def douglas_peucker(pts: np.ndarray, eps=0.045) -> np.ndarray:
    """直线插值误差 ≤ eps 的最稀疏路标点集（AWE 的离线版）。"""
    pts = np.asarray(pts, float)
    if len(pts) <= 2:
        return pts
    d = pts[:, 0] + 1j * pts[:, 1]
    a, b = d[0], d[-1]
    ab = b - a
    if abs(ab) < 1e-9:
        dists = np.abs(d - a)
    else:
        t = np.real((d - a) * np.conj(ab)) / abs(ab) ** 2
        dists = np.abs(d - (a + t * ab))
    k = int(np.argmax(dists[1:-1])) + 1
    if dists[k] > eps:
        left = douglas_peucker(pts[:k + 1], eps)
        right = douglas_peucker(pts[k:], eps)
        return np.vstack([left[:-1], right])
    return np.array([pts[0], pts[-1]])


_douglas_peucker = douglas_peucker  # 兼容旧引用


# ---------------------------------------------------------------- 单段变体
def _seg_variants(task: Task, a, b, tag: str, max_variants=3) -> List[Tuple[str, np.ndarray]]:
    """段 a→b 的结构变体：返回 [(variant_tag, interior_via_points)]。"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    occ = _occupancy(task)
    out: List[Tuple[str, np.ndarray]] = []
    path = _astar(occ, _free_cell(occ, _xy_to_ij(a, task)), _free_cell(occ, _xy_to_ij(b, task)))
    if path is not None:
        base = np.array([_ij_to_xy(p, task) for p in path])
        simp = douglas_peucker(base, eps=task.max_step * 0.625)
        if len(simp) > 2:
            out.append((f"{tag}:astar", simp[1:-1]))
        else:
            out.append((f"{tag}:direct", np.zeros((0, 2))))
    else:
        out.append((f"{tag}:direct", np.zeros((0, 2))))

    # 翼形绕行：对挡在该段上的障碍取左右 via
    u = b - a
    L = max(np.linalg.norm(u), 1e-9)
    u = u / L
    side = np.array([-u[1], u[0]])
    blocked = []
    for obs in task.obstacles:
        c = np.array(obs[:2])
        proj = float(np.clip((c - a) @ u / L, 0.0, 1.0))
        foot = a + proj * u * L
        d = np.linalg.norm(c - foot)
        if d < obs[2] + 2 * task.gripper_r:
            blocked.append((obs, proj, d))
    blocked.sort(key=lambda t: -(t[1]))  # 靠后(靠近段终点)的优先，逐段避开
    for obs, proj, d in blocked[:max_variants]:
        foot = a + proj * u * L
        for sgn_name, sgn in (("L", +1.0), ("R", -1.0)):
            via = foot + sgn * side * (obs[2] + 2 * task.gripper_r + task.max_step * 0.125)
            via = _clip_bounds(via, task)
            if (np.linalg.norm(via - a) > task.max_step
                    and np.linalg.norm(via - b) > task.max_step):
                out.append((f"{tag}:{sgn_name}@{proj:.2f}", np.array([via])))
        if len([o for o in out]) >= max_variants + 1:
            break
    # 去重
    uniq, seen = [], set()
    for name, wps in out:
        key = tuple(np.round(wps, 2).ravel())
        if key not in seen:
            seen.add(key)
            uniq.append((name, wps))
    return uniq


# ---------------------------------------------------------------- 几何修复
def _seg_blocked(task: Task, p0, p1):
    """返回首个与段 p0→p1（含夹爪半径）相交的障碍，无则 None。"""
    from ..envs.grasp2d import seg_circle_hit
    for obs in task.obstacles:
        if seg_circle_hit(p0, p1, obs[:2], obs[2] + task.obj_r + task.max_step * 0.25):
            return obs
    return None


def _simplify_clean(pts: np.ndarray, eps: float, task: Task) -> np.ndarray:
    """DP 简化，但简化产生的新段若几何碰撞则回退为原始密集点。

    DP 只保证折线误差 ≤ eps，不保证净空：窄通道处切角会把
    「贴边可过」的段变成碰撞段（trace 实测 fine 补丁 blk 0→2）。
    栅格路径按构造干净（相邻格心段侵入 ≤0.0003），回退即安全。"""
    simp = douglas_peucker(pts, eps)
    if len(simp) <= 2:
        return simp
    idx, start = [], 0
    for p in simp:                       # 每个简化点在原序列中的下标（保序子集）
        j = start
        while j < len(pts) and not np.allclose(pts[j], p):
            j += 1
        idx.append(min(j, len(pts) - 1))
        start = idx[-1]
    out = [simp[0]]
    for k in range(1, len(simp)):
        if _seg_blocked(task, out[-1], simp[k]) is None:
            out.append(simp[k])
        else:
            out.extend(pts[idx[k - 1] + 1: idx[k] + 1])
    return np.array(out)


def repair_waypoints(task: Task, wps, depth=0, fine=False) -> np.ndarray:
    """折线修复：碰撞段用 A* 最短路补丁替换（Lightning 式检索-修复）。

    fine=True 时用细膨胀边距（r+物体半径+余量）建栅格——经验机制知道某通道
    真实可通过（训练期穿越成功过），故敢用细边距；粗规划器不敢。
    """
    wps = [np.asarray(w, float) for w in np.asarray(wps, float)]
    if len(wps) < 2 or depth > 2:
        return np.array(wps)
    occ = _occupancy(task, margin=(max(task.obj_r, task.gripper_r) + task.max_step * 0.25)
                     if fine else None)  # 细边距须 < 缺口半宽，栅格才能让出缺口中心
    if fine:
        # 路点不得落在膨胀障碍内：模板重定向的中间点可能嵌进墙体，而单遍修复
        # 的 junction 段（patch 末端→w1）永不再检查，脏点会留在最终输出里。
        # 先整体吸附到最近空闲格，patch 端点即与原路点重合，junction 自动干净。
        wps = [np.array(_ij_to_xy(_free_cell(occ, _xy_to_ij(w, task)), task), float)
               for w in wps]
    out = [wps[0]]
    for w1 in wps[1:]:
        w0 = out[-1]
        if _seg_blocked(task, w0, w1) is None:
            out.append(w1)
            continue
        path = _astar(occ, _free_cell(occ, _xy_to_ij(w0, task)), _free_cell(occ, _xy_to_ij(w1, task)))
        if path is not None:
            patch = _simplify_clean(np.array([_ij_to_xy(p, task) for p in path]),
                                    eps=task.max_step * 0.375, task=task)
            out.extend(patch[1:-1])
        else:
            c = np.asarray(_seg_blocked(task, w0, w1)[:2], float)
            u = w1 - w0
            L = max(np.linalg.norm(u), 1e-9)
            side = np.array([-u[1], u[0]]) / L
            t = float(np.clip(((c - w0) @ u) / L, 0.05, 0.95))
            foot = w0 + t * u * L
            best, bs = None, -1e9
            (lox, loy), (hix, hiy) = task.bounds
            for sgn in (+1.0, -1.0):
                via = _clip_bounds(foot + sgn * side * (5 * task.gripper_r), task)
                sc = -(int(_seg_blocked(task, w0, via) is not None)
                       + int(_seg_blocked(task, via, w1) is not None)) * 10 \
                    + min(via[0] - lox, via[1] - loy, hix - via[0], hiy - via[1])
                if sc > bs:
                    bs, best = sc, via
            out.append(best)
        out.append(w1)
    return np.array(out)


# ---------------------------------------------------------------- 组合生成
def generate_candidates(task: Task, n_variants=4, seed=0) -> List[Candidate]:
    """接近段变体 × 搬运段变体 → 完整两阶段候选（保证经过物体触发抓取）。"""
    a = np.asarray(task.start, float)
    o = np.asarray(task.obj, float)
    b = np.asarray(task.goal, float)
    app = _seg_variants(task, a, o, "app", max_variants=3)[:3]
    trv = _seg_variants(task, o, b, "trv", max_variants=3)[:3]
    cands = []
    for (na, wa) in app:
        for (nt, wt) in trv:
            wp = np.array([a, *wa, o, *wt, b], float)
            wp = repair_waypoints(task, repair_waypoints(task, wp))
            cands.append(Candidate(wp, f"{na}+{nt}", {}))
    return cands
