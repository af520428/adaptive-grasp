# -*- coding: utf-8 -*-
"""预测验证选择器：用世界模型想象推演给每条候选打分，选期望成功率最高者。

分数 = w_s * 预测成功率 - w_c * 归一化代价 - w_r * 平均段风险；
同时输出逐段风险曲线，供执行期自适应插点使用。

选择器分层（E3/E3b 归因史）：
  · 结构门：两阶段任务候选必须路过物体邻域，绕物体者出局（E3 归因②）；
  · 常规模式：WM 预测有区分度（max pred ≥ COLLAPSE_EPS）→ 概率打分 + 零预测悬崖；
  · 坍缩回退：全体 pred≈0（如未见过的障碍密度，WM 失去区分度）时**不信 WM**，
    按几何安全排序：无碰撞段优先 → 最小净空裕度大者优先 → 代价小者优先。
    旧版在坍缩场用加性门槛掷骰子（trace_unfamiliar 实锤：pred=0.023 噪声
    压过全零好路、经验候选挑中贴墙死路），此处用物理量替代伪信号。
"""
from __future__ import annotations

from typing import List

import numpy as np

from ..envs.grasp2d import Grasp2DEnv, Task
from ..models.world_model import WorldModelEnsemble
from .candidates import Candidate, _seg_blocked

W_SUCCESS, W_COST, W_RISK = 1.0, 0.35, 0.5
COLLAPSE_EPS = 0.05     # max pred 低于此值 → 判定 WM 无区分度，启用几何安全回退


def path_safety(task: Task, wp) -> float:
    """路径沿线到障碍表面的最小净空裕度（已扣物体半径）。越大越安全。"""
    pts = np.asarray(wp, float)
    if not task.obstacles or len(pts) < 2:
        return 1.0
    worst = 1e9
    for (cx, cy, r) in task.obstacles:
        c = np.array([cx, cy], float)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            d = p1 - p0
            L2 = float(d @ d)
            t = 0.0 if L2 < 1e-12 else float(np.clip(((c - p0) @ d) / L2, 0.0, 1.0))
            worst = min(worst, float(np.linalg.norm(p0 + t * d - c)) - r)
    return worst - task.obj_r


def score_candidates(wm: WorldModelEnsemble, task: Task, cands: List[Candidate],
                     s0: np.ndarray) -> List[dict]:
    results = [wm.roll_out(task, c.waypoints, s0) for c in cands]
    cmax = max([r["cost"] for r in results]) or 1.0
    outs = []
    for c, r in zip(cands, results):
        c.meta["pred"] = r
        n_blk = sum(_seg_blocked(task, c.waypoints[i], c.waypoints[i + 1]) is not None
                    for i in range(len(c.waypoints) - 1))
        score = (W_SUCCESS * r["success"]
                 - W_COST * r["cost"] / cmax
                 - W_RISK * float(np.mean(r["seg_risk"]))
                 - 2.0 * n_blk)   # 几何可行性硬门槛（常规模式平票时决定性）
        outs.append({
            "name": c.name,
            "waypoints": c.waypoints,
            "score": float(score),
            "pred_success": r["success"],
            "pred_cost": r["cost"],
            "n_blk": n_blk,
            "seg_risk": r["seg_risk"],
            "pred_traj": r["traj"],
        })
    # 结构门：有合规候选在场时，不路过物体的候选出局
    obj = np.asarray(task.obj, float)
    visits = [float(np.min(np.linalg.norm(np.asarray(o["waypoints"], float) - obj, axis=1)))
              < task.grasp_r + task.max_step * 0.25 for o in outs]
    struct_pen = [0.0 if v else -1000.0 for v in visits]

    preds = [o["pred_success"] for o in outs]
    if max(preds) < COLLAPSE_EPS:
        # WM 坍缩 → 几何安全回退（净空裕度按步长尺度归一后截到 ±0.5 当次序分，不翻转主序）
        for o, sp in zip(outs, struct_pen):
            sv = float(np.clip(path_safety(task, o["waypoints"])
                               / (task.max_step / 0.08), -0.5, 0.5))
            o["score"] = (sp + (50.0 if o["n_blk"] == 0 else 0.0)
                          + 10.0 * sv - 5.0 * o["pred_cost"] / cmax)
        o_mode = "safety_fallback"
    else:
        # 零预测悬崖：WM 判 ≈0 的候选不配靠次要项翻身（E3 trace task5 实锤）
        if any(p > 0.02 for p in preds):
            struct_pen = [sp - (50.0 if p <= 0.02 else 0.0)
                          for sp, p in zip(struct_pen, preds)]
        for o, sp in zip(outs, struct_pen):
            o["score"] += sp
        o_mode = "pred"
    for o in outs:
        o["sel_mode"] = o_mode
    outs.sort(key=lambda x: -x["score"])
    return outs


def select_best(wm, task, cands, s0):
    ranked = score_candidates(wm, task, cands, s0)
    return ranked[0], ranked
