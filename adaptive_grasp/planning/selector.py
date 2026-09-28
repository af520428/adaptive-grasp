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
    # 结构门：两阶段抓取任务的路点必须经过物体邻域（否则抓取事件永不触发）。
    # WM 对绕过物体的路径判 success=0 是对的，但上面的加性几何门槛会把
    # "干净但必死"的候选顶到首位压过"贴障但可行"的候选（E3 归因②）。
    obj = np.asarray(task.obj, float)
    visits = [float(np.min(np.linalg.norm(np.asarray(r["waypoints"], float) - obj, axis=1)))
              < 0.16 for r in outs]
    if any(visits):
        for o, v in zip(outs, visits):
            if not v:
                o["score"] -= 100.0
    # 零预测门：WM 判 success≈0 的候选，只要场上存在 pred>0.02 的候选就垫底。
    # pred 量程被压缩（E1: Platt a=0.215），微小 pred 差距会被 cost/risk 项淹没，
    # 导致"必死"候选压过"pred 低但可行"的候选（E3 trace task5: pred=0.000 实跑 0/5）。
    if any(o["pred_success"] > 0.02 for o in outs):
        for o in outs:
            if o["pred_success"] <= 0.02:
                o["score"] -= 50.0
    outs.sort(key=lambda x: -x["score"])
    return outs


def select_best(wm, task, cands, s0):
    ranked = score_candidates(wm, task, cands, s0)
    return ranked[0], ranked
