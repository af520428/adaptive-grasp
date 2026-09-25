# -*- coding: utf-8 -*-
"""预测验证选择器：用世界模型想象推演给每条候选打分，选期望成功率最高者。

分数 = w_s * 预测成功率 - w_c * 归一化代价 - w_r * 平均段风险；
同时输出逐段风险曲线，供执行期自适应插点使用。
"""
from __future__ import annotations

from typing import List

import numpy as np

from ..envs.grasp2d import Task
from ..models.world_model import WorldModelEnsemble
from .candidates import Candidate, _seg_blocked

W_SUCCESS, W_COST, W_RISK = 1.0, 0.35, 0.5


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
                 - 2.0 * n_blk)   # 几何可行性硬门槛（WM 全零平票时决定性）
        outs.append({
            "name": c.name,
            "waypoints": c.waypoints,
            "score": float(score),
            "pred_success": r["success"],
            "pred_cost": r["cost"],
            "seg_risk": r["seg_risk"],
            "pred_traj": r["traj"],
        })
    outs.sort(key=lambda o: -o["score"])
    return outs


def select_best(wm, task, cands, s0):
    ranked = score_candidates(wm, task, cands, s0)
    return ranked[0], ranked
