# -*- coding: utf-8 -*-
"""经验驱动的路径抽象演化（本项目核心增量）。

把少量旧轨迹（A→B）编译成「关系化技能图」：
  · 节点 = 关系锚点（相对物体/目标/起终点弦坐标的方向-距离-净空离散桶），
    而不是绝对坐标 → 跨起终点、跨环境可复用；
  · 边 = 技能段，携带 (弦坐标系下的中间路标点模式, 成功次数, 成功率, 平均代价)；
  · 查询（新颖 A→C）= 节点再落地（grounding）+ 成功率加权 Dijkstra → 候选结构
    → 世界模型预测验证 → 执行；
  · 演化 = 执行结果写回（统计更新/新增边），陌生环境查询失败时触发变异生成
    （flank/mid 采样 + 世界模型验证 + 写回）→ 图随经验增长，自学习自进化。

对照基线：
  · 固定骨架库：只有训练期见过的有限模板，可重定向但结构不可改写 → 几何变了就失效；
  · 冻结图：可查询可再落地，但不写回、不变异 → 无法从新经验中增长。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import heapq

import numpy as np

from ..envs.grasp2d import Task
from ..planning.candidates import (Candidate, _seg_blocked, douglas_peucker,
                                   repair_waypoints)

# 离散化粒度
PROJ_BINS = 5       # 弦上投影 [0,1] 分 5 桶
CLR_BINS = 3        # 净空 {低,中,高}
ANG_BINS = 8        # 方位角 8 桶
DIST_BINS = 3       # 距离 {近,中,远}


# ---------------------------------------------------------------- 弦坐标框架
def chord_frame(a, b):
    """起点 a → 终点 b 的归一化弦坐标：x=沿弦投影/长度, y=横向偏移/长度。"""
    a = np.asarray(a, float); b = np.asarray(b, float)
    u = b - a
    L = max(np.linalg.norm(u), 1e-9)
    u = u / L
    n = np.array([-u[1], u[0]])
    return a, u, n, L


def to_chord(frame, p) -> Tuple[float, float]:
    a, u, n, L = frame
    d = np.asarray(p, float) - a
    return float(d @ u / L), float(d @ n / L)


def from_chord(frame, x, y):
    a, u, n, L = frame
    return a + u * x * L + n * y * L


def _bin(x, nb):
    return int(np.clip(x, 0.0, 0.999) * nb)


def clearance_of(task: Task, p) -> float:
    if not task.obstacles:
        return 1.0
    return float(min(np.linalg.norm(p[:2] - np.array([c[0], c[1]])) - c[2]
                     for c in task.obstacles))


# ---------------------------------------------------------------- 锚点描述子
def anchor_key(task: Task, w, start, goal) -> Tuple[str, str]:
    """把一个路标点抽象成 (key, kind)。key 是纯关系量，跨任务稳定。"""
    w = np.asarray(w, float)
    frame = chord_frame(start, goal)
    x, y = to_chord(frame, w)
    clr = clearance_of(task, w)
    clr_b = 0 if clr < task.gripper_r - task.max_step * 0.125 else (
        1 if clr < task.grasp_r else 2)
    side = "L" if y >= 0 else "R"

    d_obj = np.linalg.norm(w - np.asarray(task.obj))
    d_goal = np.linalg.norm(w - np.asarray(task.goal))
    d_start = np.linalg.norm(w - np.asarray(start))
    if d_start < task.max_step:
        return "S", "start"
    if d_goal < task.max_step:
        return "G", "goal"
    visit_r = task.grasp_r + task.max_step * 0.25
    if d_obj < visit_r:
        # 物体邻域：方位角相对「物体-起点」方向，重定向后仍指同一物理构型
        ref = np.asarray(task.obj) - np.asarray(start)
        ang = math.atan2(w[1] - task.obj[1], w[0] - task.obj[0]) - math.atan2(ref[1], ref[0])
        ab = _bin(((ang % (2 * math.pi)) / (2 * math.pi)), ANG_BINS)
        db = 0 if d_obj < task.grasp_r - task.max_step * 0.5 else (
            1 if d_obj < visit_r else 2)
        return f"O_a{ab}_d{db}", "obj"
    # 通用路点：弦投影桶 + 侧别 + 净空桶
    return f"P_x{_bin(x, PROJ_BINS)}_{side}_c{clr_b}", "path"


@dataclass
class Edge:
    u: str
    v: str
    pattern: np.ndarray        # (M,2) 中间点（弦坐标），无中间点则 (0,2)
    n: int = 0
    succ: int = 0
    cost_sum: float = 0.0

    @property
    def succ_rate(self):
        return self.succ / self.n if self.n else 0.5   # 未确认边给中性先验

    @property
    def mean_cost(self):
        return self.cost_sum / self.n if self.n else 0.0

    # ---- EmbodiedRSI 式 Beta 后验：把边当作"此技能段在此几何下可行"的假设 ----
    @property
    def beta_ab(self):
        return 1.0 + self.succ, 1.0 + self.n - self.succ   # Beta(1,1) 先验

    @property
    def beta_mean(self):
        a, b = self.beta_ab
        return a / (a + b)

    @property
    def beta_var(self):
        a, b = self.beta_ab
        return a * b / ((a + b) ** 2 * (a + b + 1))

    @property
    def voi(self):
        """一次匹配试验的期望后验方差缩减（Value of Information）。"""
        a, b = self.beta_ab
        p = a / (a + b)

        def var(aa, bb):
            return aa * bb / ((aa + bb) ** 2 * (aa + bb + 1))

        return self.beta_var - (p * var(a + 1, b) + (1 - p) * var(a, b + 1))


@dataclass
class SkillGraph:
    edges: Dict[Tuple[str, str], Edge] = field(default_factory=dict)
    origin: str = "A"          # 经验来源标签（便于实验统计）

    # ---------- 编译：轨迹 → 图 ----------
    def compile(self, task: Task, waypoints: np.ndarray, success: bool, cost: float = 0.0,
                start=None, goal=None):
        """把一条稀疏路标点轨迹（及其结局）编译进图。"""
        start = np.asarray(task.start if start is None else start, float)
        goal = np.asarray(task.goal if goal is None else goal, float)
        wp = [np.asarray(w, float) for w in np.asarray(waypoints)]
        if len(wp) < 2:
            return []
        # 抓取结构保护：执行轨迹采样+DP 可能抹掉物体近旁折点，使图退化为
        # 绕过物体的 S→G 死路边（E3 归因①）。编译前保证存在 O 邻域锚点。
        d_obj_all = [float(np.linalg.norm(w - np.asarray(task.obj))) for w in wp]
        jd = int(np.argmin(d_obj_all))
        if d_obj_all[jd] >= task.grasp_r + task.max_step * 0.25:
            side = wp[jd] - np.asarray(task.obj)
            side = side / max(np.linalg.norm(side), 1e-9)
            wp.insert(jd + 1, np.asarray(task.obj)
                      + 0.75 * (task.grasp_r + task.max_step * 0.25) * side)
        keys = [anchor_key(task, w, start, goal)[0] for w in wp]
        # 相邻重复 key 合并成锚点序列，并记录每个锚点首次出现的 wp 下标
        seq, first_idx = [keys[0]], [0]
        for j, k in enumerate(keys[1:], start=1):
            if k != seq[-1]:
                seq.append(k)
                first_idx.append(j)
        frame = chord_frame(start, goal)
        for i in range(len(seq) - 1):
            u, v = seq[i], seq[i + 1]
            p, q = first_idx[i], first_idx[i + 1]
            pat = [to_chord(frame, m) for m in wp[p + 1: q]]
            e = self.edges.get((u, v))
            if e is None:
                e = Edge(u, v, np.array(pat, float).reshape(len(pat), 2))
                self.edges[(u, v)] = e
            elif pat:
                e.pattern = np.array(pat, float).reshape(len(pat), 2)  # 采用最新模式
            e.n += 1
            e.succ += int(bool(success))
            e.cost_sum += float(cost)
        return seq

    # ---------- 查询：再落地 + 图搜索 ----------
    def ground(self, key: str, task: Task) -> Optional[np.ndarray]:
        start = np.asarray(task.start, float)
        goal = np.asarray(task.goal, float)
        frame = chord_frame(start, goal)
        if key == "S":
            return start
        if key == "G":
            return goal
        if key.startswith("O_"):
            # "O_a3_d1" → 方位桶 3，距离桶 1
            a, d = key.split("_")[1][1:], int(key.split("_d")[-1])
            ang = (int(a) + 0.5) / ANG_BINS * 2 * math.pi
            ref = np.asarray(task.obj) - start
            base = math.atan2(ref[1], ref[0])
            r = (0.06, 0.12, 0.18)[d]
            return np.asarray(task.obj) + r * np.array([math.cos(base + ang),
                                                        math.sin(base + ang)])
        if key.startswith("P_x"):
            parts = key.split("_")            # ["P", "x2", "R", "c1"]
            x = (int(parts[1][1:]) + 0.5) / PROJ_BINS
            side = 1.0 if parts[2] == "L" else -1.0
            clr_b = int(parts[3][1:])
            # 再落地：被挡时优先吸附到最近障碍对的缺口中心（经验标记"此处穿越结构"，
            # 场景分析回答"结构开口在哪"——这是经验跨几何迁移的关键机制）
            p0 = from_chord(frame, x, 0.0)
            need = self._needed_offset(task, p0)
            if need > 0:
                gap_pt = self._nearest_gap(task, p0)
                if gap_pt is not None:
                    return gap_pt
            off = (task.gripper_r,
                   2 * task.gripper_r + task.max_step * 0.125,
                   3 * task.gripper_r + task.max_step * 0.5)[min(clr_b, 2)] \
                if need <= 0 else need
            return from_chord(frame, x, side * off)
        return None

    @staticmethod
    def _nearest_gap(task: Task, p):
        """p 被挡时，找最近的可通行缺口：取离 p 最近的两个障碍，若其边缘间隙
        足以过物体（>2*物体半径+余量）且两圆心连线上没有第三圆遮挡（隔圆伪缺口排除——
        墙链上非相邻圆对的"间隙"中间隔着别的圆，实际封死），返回缺口中点。"""
        from ..envs.grasp2d import seg_circle_hit
        best, best_d = None, 1e9
        for i in range(len(task.obstacles)):
            for j in range(i + 1, len(task.obstacles)):
                a = np.array(task.obstacles[i][:2]); b = np.array(task.obstacles[j][:2])
                edge_gap = np.linalg.norm(b - a) - task.obstacles[i][2] - task.obstacles[j][2]
                if edge_gap < 2 * task.obj_r + task.max_step * 0.5:
                    continue
                visible = True
                for k, c in enumerate(task.obstacles):
                    if k in (i, j):
                        continue
                    if seg_circle_hit(a, b, np.array(c[:2]), c[2] + task.obj_r):
                        visible = False
                        break
                if not visible:
                    continue
                mid = (a + b) / 2
                d = np.linalg.norm(mid - p)
                if d < best_d:
                    best_d, best = d, mid
        return best

    @staticmethod
    def _needed_offset(task: Task, p) -> float:
        """p 点若被障碍占据，给出最小侧移幅度；否则 0。"""
        best = 0.0
        for (cx, cy, r) in task.obstacles:
            d = np.linalg.norm(p - np.array([cx, cy]))
            if d < r + task.gripper_r - task.max_step * 0.125:
                best = max(best, r + task.gripper_r + task.max_step * 0.25 - d)
        return best

    def _rewrite_blocked_segments(self, task: Task, wp, passes=2) -> np.ndarray:
        """穿越段重写（Lightning 原则）：仅当粗修复后仍存在被挡段时，才交给
        细边距 A* 补丁修复——细边距是「经验知道此通道真实可通过」的特权，
        只花在粗规划器确实无解的路径上；粗修复已解决的普通路径零扰动
        （细补丁贴障 0.12，物理余量仅 0.02，滥用于普通路径反而制造擦碰）。"""
        wp = np.asarray(wp, float)
        if any(_seg_blocked(task, wp[i], wp[i + 1]) is not None
               for i in range(len(wp) - 1)):
            return repair_waypoints(task, wp, fine=True)
        return wp

    def query(self, task: Task, min_succ=0.45, k=1) -> List[Candidate]:
        """图搜索：再落地 → 成功率加权最短路 → 候选路标点序列。

        k>1 时用边惩罚迭代抽多条不同路径（演化图的经验广度进入候选池）。
        """
        if not self.edges:
            return []
        adj: Dict[str, List[Tuple[str, Edge]]] = {}
        nodes = set()
        for (u, v), e in self.edges.items():
            if e.n >= 2 and e.succ_rate < min_succ:  # 两次以上观测才判死刑
                continue  # 演化选择压力：失败结构不参与新规划
            adj.setdefault(u, []).append((v, e))
            nodes.update([u, v])
        gpos = {k0: self.ground(k0, task) for k0 in nodes}
        gpos = {k0: p for k0, p in gpos.items() if p is not None}
        if "S" not in gpos or "G" not in gpos:
            return []
        # Dijkstra（代价 = 几何距离 * 风险因子 + 段代价），但带任务结构约束：
        # 状态=(锚点, 阶段)，阶段 0=抓取前 / 1=已抓取，途经 O_* 锚点翻转到 1，
        # 终点必须取 (G,1)。写回膨胀出的 S→G 捷径边无法再构造绕过物体的"贪近路"
        # 候选（evolve 回归 trace：10→41 条边后 Dijkstra 选中必死捷径）。
        out, seen, penalty = [], set(), {}
        frame = chord_frame(task.start, task.goal)
        for _ in range(k):
            dist, prev = {("S", 0): 0.0}, {}
            pq = [(0.0, "S", 0)]
            while pq:
                d0, u, ph = heapq.heappop(pq)
                if d0 > dist.get((u, ph), 1e18) + 1e-12:
                    continue
                for v, e in adj.get(u, []):
                    if v not in gpos:
                        continue
                    ph2 = 1 if (ph == 1 or v.startswith("O_")) else 0
                    geo = np.linalg.norm(gpos[u] - gpos[v])
                    risk = 1.0 + 1.5 * (1.0 - e.succ_rate)
                    c = d0 + geo * risk * (1.0 + penalty.get((u, v), 0.0)) \
                        + 0.15 * e.mean_cost
                    if c < dist.get((v, ph2), 1e18) - 1e-12:
                        dist[(v, ph2)] = c
                        prev[(v, ph2)] = ((u, ph), e)
                        heapq.heappush(pq, (c, v, ph2))
            if ("G", 1) not in dist:
                break
            # 回溯
            chain, cur = [], ("G", 1)
            while cur in prev:
                chain.append(prev[cur])
                cur = prev[cur][0]
            chain.reverse()
            names = tuple(e.v for (_, e) in chain)
            if names in seen:
                break
            seen.add(names)
            # 拼装路标点：锚点 + 边模式（弦坐标 → 新任务弦坐标）
            wp = [task.start]
            for (_, e) in chain:
                for (x, y) in (e.pattern if e.pattern.size else []):
                    wp.append(from_chord(frame, x, y))
                pv = gpos.get(e.v)
                if pv is None:
                    pv = task.goal
                wp.append(pv)
            wp = [np.asarray(w, float) for w in wp]
            arr = douglas_peucker(np.array(wp), eps=task.max_step * 0.375) \
                if len(wp) > 2 else np.array(wp)
            arr = repair_waypoints(task, arr)
            arr = self._rewrite_blocked_segments(task, arr)  # 缺口重写必须在修复之后（权威）
            name = "graph:" + ">".join(["S"] + list(names))
            out.append(Candidate(arr, name, {"graph_path": list(names)}))
            for (_, e) in chain:
                penalty[(e.u, e.v)] = penalty.get((e.u, e.v), 0.0) + 0.8
        return out

    # ---------- 演化：变异生成 + 写回 ----------
    def mutate_candidates(self, task: Task, n_samples=6, seed=0) -> List[Candidate]:
        """陌生环境查询失败/低置信时：按图已有结构的风格采样新结构。"""
        rng = np.random.default_rng(seed)
        frame = chord_frame(task.start, task.goal)
        cands = []
        for _ in range(n_samples):
            k = rng.integers(1, 3)
            xs = sorted(rng.uniform(0.15, 0.85, k))
            wp = [np.asarray(task.start, float)]
            for x in xs:
                side = 1.0 if rng.random() < 0.5 else -1.0
                off = rng.uniform(0.05, 0.25)
                p = from_chord(frame, x, side * off)
                need = self._needed_offset(task, p)
                if need > 0:
                    p = from_chord(frame, x, side * (off + need))
                wp.append(np.clip(p, 0.02, 0.98))
            wp.append(np.asarray(task.goal, float))
            wp_r = repair_waypoints(task, np.array(wp))
            cands.append(Candidate(wp_r, f"mutate_{len(cands)}", {"mutated": True}))
        return cands

    def write_back(self, task: Task, waypoints: np.ndarray, success: bool, cost: float = 0.0):
        """执行结局写回（自进化）：统计更新或新增边。"""
        self.compile(task, waypoints, success, cost)

    # ---------- VOI 主动试探（EmbodiedRSI 式：假设驱动的经验获取） ----------
    def probe_targets(self, task: Task, k=3, prefer=None) -> List[Tuple[float, str, str, Edge]]:
        """按 单位代价期望信息增益 排序可落地的不确定边，返回 (voi/(geo+0.1), u, v, e)。

        prefer 给定时只在当前图路径用到的边里选（决策相关试验：试验结局会改变规划）。
        """
        out = []
        for (u, v), e in self.edges.items():
            if u == "S" and v == "G":
                continue                      # 绕过物体的捷径不值得试探
            if prefer is not None and (u, v) not in prefer:
                continue
            pu, pv = self.ground(u, task), self.ground(v, task)
            if pu is None or pv is None:
                continue
            geo = float(np.linalg.norm(np.asarray(pv) - np.asarray(pu)))
            if geo < 0.03:
                continue
            out.append((e.voi / (geo + 0.1), u, v, e))
        out.sort(key=lambda t: -t[0])
        return out[:k]

    def probe_edge(self, u: str, v: str, success: bool, cost: float = 0.0):
        """匹配试验结局写回：成功/失败都更新该边的 Beta 后验（失败也是信息）。"""
        e = self.edges.get((u, v))
        if e is not None:
            e.n += 1
            e.succ += int(bool(success))
            e.cost_sum += float(cost)

    # ---------- 统计 ----------
    def stats(self):
        confirmed = sum(1 for e in self.edges.values() if e.n > 0)
        good = sum(1 for e in self.edges.values() if e.n > 0 and e.succ_rate >= 0.5)
        nodes = set()
        for (u, v) in self.edges:
            nodes.update([u, v])
        return {"nodes": len(nodes), "edges": len(self.edges),
                "confirmed_edges": confirmed, "good_edges": good}
