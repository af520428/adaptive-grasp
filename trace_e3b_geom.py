# -*- coding: utf-8 -*-
"""trace 第 2 步：几何级诊断。

  1) test[0] 墙链 dump，找「真缺口」（相邻对、edge_gap>=0.24、连线无第三圆遮挡）；
  2) 对比 SkillGraph._nearest_gap 返回值（是否选中隔圆伪缺口）；
  3) fine A*(margin=0.12) 能否从 obj 栅格走到 goal 栅格；简化补丁的 blk 数；
  4) 修正版 oracle（真缺口 ± 垂直引导段）物理执行，lead=0 为急转对照。

运行: python trace_e3b_geom.py
"""
import numpy as np

from adaptive_grasp.envs.grasp2d import Grasp2DEnv, seg_circle_hit
from adaptive_grasp.envs.hard_layouts import wall_test_layouts
from adaptive_grasp.exec.executor import AdaptiveExecutor
from adaptive_grasp.memory.skill_graph import SkillGraph
from adaptive_grasp.planning.candidates import (_astar, _free_cell, _ij_to_xy,
                                                _occupancy, _seg_blocked,
                                                _xy_to_ij, douglas_peucker)

OBJ_R = Grasp2DEnv.OBJ_R


def true_gap(task):
    """真缺口：edge_gap>=0.24 且两圆心连线上无第三圆（留物体半径）遮挡的最近对。"""
    obs = task.obstacles
    best, best_d = None, 1e9
    for i in range(len(obs)):
        for j in range(i + 1, len(obs)):
            a, b = np.array(obs[i][:2]), np.array(obs[j][:2])
            edge_gap = np.linalg.norm(b - a) - obs[i][2] - obs[j][2]
            if edge_gap < 0.24:
                continue
            clear = True
            for k, c in enumerate(obs):
                if k in (i, j):
                    continue
                if seg_circle_hit(a, b, np.array(c[:2]), c[2] + OBJ_R):
                    clear = False
                    break
            if not clear:
                continue
            mid = (a + b) / 2
            d = np.linalg.norm(mid - np.asarray(task.obj))
            if d < best_d:
                best_d, best = d, mid
    return best


def dump(task):
    obs = task.obstacles
    centers = np.array([o[:2] for o in obs])
    c0 = centers.mean(0)
    _, _, vt = np.linalg.svd(centers - c0)
    axis = vt[0]
    proj = (centers - c0) @ axis
    order = np.argsort(proj)
    print("墙链（沿链排序）: r / 链上偏移 / 到下一个圆的 edge_gap")
    for a, b in zip(order[:-1], order[1:]):
        ca, cb = obs[a], obs[b]
        gap = np.linalg.norm(np.array(cb[:2]) - np.array(ca[:2])) - ca[2] - cb[2]
        print(f"  r={ca[2]:.2f} @off={proj[a]:+.3f}  ->  gap={gap:.3f}")
    print(f"  r={obs[order[-1]][2]:.2f} @off={proj[order[-1]]:+.3f}")
    tg = true_gap(task)
    ng = SkillGraph._nearest_gap(task, np.asarray(task.obj))
    ng_pt = ng[0] if ng is not None else None
    same = ng_pt is not None and np.allclose(tg, ng_pt)
    print(f"真缺口 center={np.round(tg, 3).tolist()}")
    print(f"_nearest_gap 返回={np.round(ng_pt, 3).tolist()} "
          f"{'<-- 一致' if same else '<-- 不一致（选中伪缺口）'}")
    return tg


def fine_astar_check(task, tg):
    occ = _occupancy(task, margin=0.12)
    p0 = _free_cell(occ, _xy_to_ij(task.obj))
    p1 = _free_cell(occ, _xy_to_ij(task.goal))
    path = _astar(occ, p0, p1)
    print(f"\n[fine A* margin=0.12] 自由格比例={1 - occ.mean():.3f} "
          f"start_cell={p0} goal_cell={p1} "
          f"path={'None' if path is None else f'{len(path)} 格'}")
    if path is None:
        return None
    pts = np.array([_ij_to_xy(p) for p in path])
    simp = douglas_peucker(pts, eps=0.03)
    blk = [i for i in range(len(simp) - 1)
           if _seg_blocked(task, simp[i], simp[i + 1]) is not None]
    near = float(np.min(np.linalg.norm(pts - tg, axis=1)))
    print(f"  简化后 {len(simp)} 点, blk={len(blk)}{blk}, "
          f"路径离真缺口最近 {near:.3f}")
    return simp


def main():
    task = wall_test_layouts(6, 33)[0]
    print(f"obj={tuple(round(v, 3) for v in task.obj)} "
          f"goal={tuple(round(v, 3) for v in task.goal)} obs={len(task.obstacles)}")
    tg = dump(task)
    fine_astar_check(task, tg)

    # 修正版 oracle：真缺口 ± 垂直引导段（lead=0 为缺口处急转对照）
    obs = task.obstacles
    d2 = sorted((np.linalg.norm(np.array(o[:2]) - tg), o) for o in obs)
    a, b = np.array(d2[0][1][:2]), np.array(d2[1][1][:2])
    n_ = (b - a) / np.linalg.norm(b - a)
    perp = np.array([-n_[1], n_[0]])
    if perp @ (np.asarray(task.goal) - np.asarray(task.obj)) < 0:
        perp = -perp
    print(f"\n穿越方向 perp={np.round(perp, 3).tolist()}")

    from adaptive_grasp.models.world_model import WorldModelEnsemble
    wm = WorldModelEnsemble(n_members=1, seed=0)  # 仅接口占位；自适应分支已全关
    # 纯跟随执行器：refine/prune/replan 阈值全部抬到不可能触发，
    # 执行动力学与 WM 预测质量解耦（否则未训练 WM 的乱预测会污染物理测试）
    for lead in (0.30, 0.20, 0.0):
        wp = (np.array([task.start, task.obj, tg - lead * perp,
                        tg + lead * perp, task.goal], float) if lead > 0 else
              np.array([task.start, task.obj, tg, task.goal], float))
        blk = [i for i in range(len(wp) - 1)
               if _seg_blocked(task, wp[i], wp[i + 1]) is not None]
        ok, reasons = 0, {}
        for i in range(20):
            ex = AdaptiveExecutor(wm, risk_high=9, dev_thresh=9,
                                  allow_prune=False, allow_replan=False)
            res = ex.execute(Grasp2DEnv(task, seed=900 + i), wp)
            ok += int(res["success"])
            key = "success" if res["success"] else str(res["info"].get("fail_reason"))
            reasons[key] = reasons.get(key, 0) + 1
        print(f"oracle lead={lead}: wp_blk={len(blk)}{blk}  success {ok}/20  {reasons}")


if __name__ == "__main__":
    main()
