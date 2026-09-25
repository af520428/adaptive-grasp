# -*- coding: utf-8 -*-
"""总控 Agent：候选来源（图/库/从头规划）→ 世界模型预测验证 → 自适应执行 → 经验写回。

四种模式（实验对照）：
  scratch       从头 A* 规划，不用经验
  fixed_bank    固定骨架库：训练任务的模板做相似变换重定向，结构不可改写
  frozen_graph  技能图可查询再落地，但不写回、不变异
  evolve_graph  完整闭环：查询 + 变异 + 写回（自学习自进化）
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

from .envs.grasp2d import Grasp2DEnv, Task
from .exec.executor import AdaptiveExecutor
from .memory.skill_graph import SkillGraph
from .models.world_model import WorldModelEnsemble
from .planning.candidates import (Candidate, douglas_peucker, generate_candidates,
                                   repair_waypoints)
from .planning.selector import select_best, score_candidates

MODES = ("scratch", "fixed_bank", "frozen_graph", "evolve_graph")


def retarget_template(template: np.ndarray, old: Task, new: Task) -> np.ndarray:
    """相似变换：把旧任务的骨架映射到新起终点（固定库基线的全部能力）。"""
    a0, b0 = np.asarray(old.start, float), np.asarray(old.goal, float)
    a1, b1 = np.asarray(new.start, float), np.asarray(new.goal, float)
    v0, v1 = b0 - a0, b1 - a1
    s = np.linalg.norm(v1) / max(np.linalg.norm(v0), 1e-9)
    c, sn = (v1 @ v0) / (np.linalg.norm(v0) * np.linalg.norm(v1)), 1.0
    c = np.clip(c, -1, 1)
    sn = np.sign(np.cross(v0, v1)) * np.sqrt(max(1 - c * c, 0.0))
    R = np.array([[c, -sn], [sn, c]])
    out = [a1 + s * (R @ (np.asarray(p, float) - a0)) for p in np.asarray(template, float)]
    # 物体位置不是起终点相似变换的函数：把最接近旧物体的路标点重定到新物体
    tpl = np.asarray(template, float)
    j = int(np.argmin([np.linalg.norm(np.asarray(p, float) - np.asarray(old.obj))
                       for p in tpl]))
    out[j] = np.asarray(new.obj, float)
    return np.array(out)


class GraspAgent:
    def __init__(self, wm: WorldModelEnsemble, mode="evolve_graph",
                 executor: Optional[AdaptiveExecutor] = None,
                 bank: Optional[List[Tuple[Task, np.ndarray]]] = None,
                 graph: Optional[SkillGraph] = None,
                 mutate_when_below=0.10, seed=0):
        assert mode in MODES
        self.wm = wm
        self.mode = mode
        self.executor = executor or AdaptiveExecutor(wm)
        self.bank: List[Tuple[Task, np.ndarray]] = bank or []
        self.graph = graph if graph is not None else SkillGraph()
        self.mutate_when_below = mutate_when_below
        self.seed = seed
        self.history = []  # (task, res, chosen_name)

    # ---------- 学习阶段：A→B 经验 ----------
    def learn_episode(self, task: Task, waypoints: np.ndarray, success: bool, cost: float):
        """把一条（结构已验证的）经验并入骨架库与技能图。"""
        self.bank.append((task, np.asarray(waypoints, float)))
        self.graph.compile(task, np.asarray(waypoints, float), success, cost)

    # ---------- 计划 ----------
    def plan(self, task: Task, k_variants=4) -> Tuple[dict, List[dict]]:
        s0 = np.array([*task.start, *task.obj, 0.0])
        cands: List[Candidate] = []
        if self.mode == "scratch":
            cands = generate_candidates(task, n_variants=k_variants, seed=self.seed)
        elif self.mode == "fixed_bank":
            for (old, tpl) in self.bank:
                cands.append(Candidate(retarget_template(tpl, old, task),
                                       f"bank:{id(old)%1000}", {}))
            cands += generate_candidates(task, n_variants=1, seed=self.seed)  # 保底直连
        else:
            qc = self.graph.query(task)
            cands += qc
            # 整体经验模板重定向 + 缺口重写：结构来自经验，穿越段按新场景改写
            # （区别于 fixed_bank：bank 只重定向不改写；这里被挡的段按场景缺口重写）
            for bi, (old_task, tpl) in enumerate(self.bank):
                wp = retarget_template(tpl, old_task, task)
                wp = repair_waypoints(task, wp)
                wp = self.graph._rewrite_blocked_segments(task, wp)
                cands.append(Candidate(wp, f"graph_rewrite:{bi}", {"rewritten": True}))
            # 图置信不足时：演化模式触发变异；冻结图/演化模式都补常规候选
            best_pred = 0.0
            if qc:
                ranked0 = score_candidates(self.wm, task, qc, s0)
                best_pred = ranked0[0]["pred_success"]
            if (not qc or best_pred < self.mutate_when_below) and self.mode == "evolve_graph":
                cands += self.graph.mutate_candidates(task, n_samples=5, seed=self.seed)
            cands += generate_candidates(task, n_variants=1, seed=self.seed)
        ranked = score_candidates(self.wm, task, cands, s0)
        return ranked[0], ranked

    # ---------- 执行 ----------
    def act(self, env: Grasp2DEnv, task: Optional[Task] = None) -> dict:
        task = task or env.task
        best, ranked = self.plan(task)
        res = self.executor.execute(env, best["waypoints"], best["seg_risk"])
        res["chosen"] = best["name"]
        res["pred_success"] = best["pred_success"]
        # —— 经验写回（仅演化模式；只固化成功经验，失败不写入结构）——
        if self.mode == "evolve_graph" and res["success"]:
            executed = douglas_peucker(res["traj"][:, :2], eps=0.05) \
                if len(res["traj"]) > 4 else res["traj"][:, :2]
            self.graph.write_back(task, executed, True, float(res["steps"]))
        self.history.append((task, res, best["name"]))
        res["ranked_names"] = [r["name"] for r in ranked[:6]]
        return res
