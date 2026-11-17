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
from .models.world_model import WorldModelEnsemble, collect_transitions_path
from .planning.candidates import (Candidate, douglas_peucker, generate_candidates,
                                   repair_waypoints)
from .planning.selector import COLLAPSE_EPS, select_best, score_candidates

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
                 mutate_when_below=0.10, seed=0, belief_adapt=False,
                 env_factory=None):
        assert mode in MODES
        self.wm = wm
        self.mode = mode
        self.executor = executor or AdaptiveExecutor(wm)
        self.bank: List[Tuple[Task, np.ndarray]] = bank or []
        self.graph = graph if graph is not None else SkillGraph()
        self.mutate_when_below = mutate_when_below
        self.seed = seed
        # 探针环境工厂：2D 默认；3D 层注入同接口的 MuJoCo 环境
        self.env_factory = env_factory or (lambda t, sd: Grasp2DEnv(t, seed=sd))
        self.history = []  # (task, res, chosen_name)
        # SCOUT 式测试期适应：WM 坍缩时用探针环境的真实转移更新共享 belief
        self.belief_adapt = belief_adapt
        self._belief_sig = None
        self._belief_done = False
        self.belief_info = None
        # EmbodiedRSI 式主动演化：每任务一次 VOI 匹配试探（evolve 模式）
        self._probe_sig = None
        self.n_probes = 0

    @staticmethod
    def _task_sig(task: Task):
        return (tuple(np.round(task.start, 4)), tuple(np.round(task.obj, 4)),
                tuple(np.round(task.goal, 4)),
                tuple(tuple(np.round(o, 4)) for o in task.obstacles))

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
            # 演化模式从演化图抽多条路径（经验广度进候选池）；冻结图只信一条最短路
            qc = self.graph.query(task, k=3 if self.mode == "evolve_graph" else 1)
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
    def _probe_trial(self, task: Task, pu, pv):
        """匹配试探：start→pu 接近段失败则作废（None）；pu→pv 段的结局才是该边的证据。"""
        env = self.env_factory(task, self.seed + 777)
        s = env.state()
        steps = 0
        for li, tgt in enumerate((np.asarray(pu, float), np.asarray(pv, float))):
            reached = False
            while steps < 300:
                d = tgt - s[:2]
                n = np.linalg.norm(d)
                if n < env.MAX_STEP * 0.375:
                    reached = True
                    break
                a = d / max(n, 1e-9) * min(n, env.MAX_STEP)
                res = env.step(a)
                s = res.obs
                steps += 1
                if res.done:
                    return (True if res.success else (None if li == 0 else False)), steps
            if not reached:
                return (None if li == 0 else False), steps
        return True, steps

    def act(self, env: Grasp2DEnv, task: Optional[Task] = None) -> dict:
        task = task or env.task
        # —— VOI 主动试探（仅演化模式，每任务一次）：先消解不确定边，再规划 ——
        if self.mode == "evolve_graph":
            sig = self._task_sig(task)
            if sig != self._probe_sig:
                self._probe_sig = sig
                # 决策相关：只试探当前图路径上的不确定边（结局会改变规划）
                used = set()
                for c in self.graph.query(task, k=3):
                    nodes = ["S"] + c.meta.get("graph_path", [])
                    used.update(zip(nodes[:-1], nodes[1:]))
                targets = self.graph.probe_targets(task, k=1, prefer=used)
                if targets and targets[0][0] > 0.025:
                    _, u, v, _e = targets[0]
                    pu, pv = self.graph.ground(u, task), self.graph.ground(v, task)
                    outcome, psteps = self._probe_trial(task, pu, pv)
                    if outcome is not None:
                        self.graph.probe_edge(u, v, outcome, float(psteps))
                        self.n_probes += 1
        best, ranked = self.plan(task)
        adapted = False
        if self.belief_adapt and self.wm.belief_dim > 0:
            sig = self._task_sig(task)
            if sig != self._belief_sig:
                self.wm.reset_belief()
                self._belief_sig = sig
                self._belief_done = False
            if not self._belief_done and ranked[0]["pred_success"] < COLLAPSE_EPS:
                # WM 坍缩：沿几何可行路径在探针环境真实执行，收集干净转移更新 belief
                probe_cands = generate_candidates(task, n_variants=2, seed=self.seed)
                trans = []
                for pc in probe_cands[:2]:
                    probe = self.env_factory(task, self.seed + 999)
                    trans += collect_transitions_path(probe, pc.waypoints)
                # 数据质量门：探针路径本身不可行时（如密封墙测试缺口窄于栅格阈值），
                # 碰撞主导的数据会把 belief 教坏——宁可不适应
                if trans and np.mean([t.events[1] for t in trans]) <= 0.25:
                    self.belief_info = self.wm.adapt_belief(trans, steps=200, lr=1e-2)
                    adapted = True
                self._belief_done = True
                if adapted:
                    best, ranked = self.plan(task)
        res = self.executor.execute(env, best["waypoints"], best["seg_risk"])
        res["chosen"] = best["name"]
        res["pred_success"] = best["pred_success"]
        res["belief_adapted"] = adapted
        # —— 经验写回（仅演化模式；成功与失败都写回——失败经 Beta 后验沉淀为
        #    选择压力：n≥2 且成功率<0.45 的边被查询排除，图从此能"学到坏结构"）——
        if self.mode == "evolve_graph":
            executed = douglas_peucker(res["traj"][:, :2], eps=task.max_step * 0.625) \
                if len(res["traj"]) > 4 else res["traj"][:, :2]
            self.graph.write_back(task, executed, res["success"], float(res["steps"]))
        self.history.append((task, res, best["name"]))
        res["ranked_names"] = [r["name"] for r in ranked[:6]]
        return res
