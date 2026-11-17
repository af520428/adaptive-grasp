# -*- coding: utf-8 -*-
"""执行期自适应插点（风险门控）。

机制（对应论文组合：AWE 稀疏化 + Foresight 式风险监测 + WM 局部验证）：
  · 段风险 = 该段世界模型预测风险（来自选择器）+ 在线预测-观测偏差滑动均值
  · 高风险段 → 插入 1/3、2/3 细分路标点，并用世界模型验证插点后预期不降
  · 低风险段 → 尝试 AWE 式剪枝（跳到下下个路标点），同样经世界模型验证
  · 连续偏差超阈 → 从当前状态局部重规划（恢复），计入 replans
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from ..envs.grasp2d import Grasp2DEnv, Task, task_state_features
from ..models.world_model import WorldModelEnsemble
from ..planning.candidates import Candidate, generate_candidates
from ..planning.selector import select_best


class AdaptiveExecutor:
    def __init__(self, wm: WorldModelEnsemble,
                 risk_high=0.30, dev_thresh=0.045, dev_window=6,
                 refine_max=2, allow_prune=True, allow_replan=True, verbose=False):
        self.wm = wm
        self.risk_high = risk_high
        self.dev_thresh = dev_thresh
        self.dev_window = dev_window
        self.refine_max = refine_max
        self.allow_prune = allow_prune
        self.allow_replan = allow_replan
        self.verbose = verbose

    # ---------- 工具 ----------
    def _toward(self, s, tgt, max_step):
        d = np.asarray(tgt, float) - s[:2]
        n = np.linalg.norm(d)
        return d / max(n, 1e-9) * min(n, max_step)

    def _insert_refine(self, task, s, wp_rest, depth=0):
        """对 [当前, *wp_rest] 的高风险首段做细分；世界模型验证插点不降。"""
        if depth >= self.refine_max or len(wp_rest) == 0:
            return wp_rest
        cur = s[:2]
        nxt = np.asarray(wp_rest[0], float)
        thirds = [cur + (nxt - cur) * (i / 3.0) for i in (1, 2)]
        base = self.wm.roll_out(task, np.array([cur, *wp_rest]), s)["success"]
        refined = self.wm.roll_out(task, np.array([cur, *thirds, *wp_rest]), s)["success"]
        if refined >= base - 0.02:
            return np.array(thirds + list(wp_rest))
        return wp_rest

    def _prune(self, task, s, wp_rest):
        """低风险稀疏化：跳过下一个路标点（AWE 式），世界模型验证不降。"""
        if len(wp_rest) < 2:
            return wp_rest
        cur = s[:2]
        skip = self.wm.roll_out(task, np.array([cur, *wp_rest[1:]]), s)["success"]
        keep = self.wm.roll_out(task, np.array([cur, *wp_rest]), s)["success"]
        if skip >= keep - 0.02:
            return wp_rest[1:]
        return wp_rest

    def _replan(self, task, s):
        # 以当前真实状态为起点重构造任务（物体可能已被踢离原位）
        from dataclasses import replace
        cur_task = replace(task, start=tuple(s[:2]), obj=tuple(s[2:4]))
        cands = generate_candidates(cur_task, seed=int(abs(s[0]) * 1e4) % 9999)
        best, _ = select_best(self.wm, cur_task, cands, s)
        return best["waypoints"], best["name"]

    # ---------- 主执行循环 ----------
    def execute(self, env: Grasp2DEnv, waypoints: np.ndarray, seg_risk=None):
        task = env.task
        env.reset()
        s = env.state()
        wp = [np.asarray(w, float) for w in waypoints]
        wp = wp[1:] if len(wp) > 1 else wp  # 首点即起点
        if seg_risk is None:
            seg_risk = [0.0] * len(wp)
        seg_risk = list(seg_risk) + [0.0] * (len(wp) - len(seg_risk))

        stats = {"inserted": 0, "pruned": 0, "replans": 0,
                 "wp_initial": len(wp), "wp_replan": 0}
        seg_origin = s[:2].copy()   # 当前段起点（用于判断原始段长）
        traj, dev_hist = [s.copy()], []
        done, success, info = False, False, {}
        step = 0
        while not done and step < env.max_steps:
            if len(wp) == 0:
                break
            tgt = wp[0]
            if np.linalg.norm(s[:2] - tgt) < env.MAX_STEP * 0.25:
                wp.pop(0)
                seg_risk.pop(0)
                seg_origin = s[:2].copy()
                continue
            a = self._toward(s, tgt, env.MAX_STEP)
            dobj, probs, all_p = self.wm.predict_step(task, s, a)
            res = env.step(a)
            s2 = res.obs
            # 偏差聚焦在不确定量（物体动力学）上；夹爪是指令已知量
            dev = float(np.linalg.norm(s2[2:4] - (s[2:4] + dobj)))
            dev_hist.append(dev)
            traj.append(s2.copy())
            s = s2
            step += 1

            if res.done:
                done, success, info = True, res.success, res.info
                break

            # —— 在线风险监测与结构调整 ——
            seg_risk[0] = 0.7 * seg_risk[0] + 0.3 * (dev / self.dev_thresh)
            recent = np.mean(dev_hist[-self.dev_window:])
            in_approach_zone = (s[4] < 0.5 and
                                np.linalg.norm(s[:2] - np.asarray(task.obj))
                                < task.grasp_r + task.gripper_r + task.max_step * 0.25)
            seg_long = np.linalg.norm(seg_origin - np.asarray(wp[0])) > 2 * task.gripper_r
            if (len(wp) > 0 and np.linalg.norm(s[:2] - wp[0])
                    < task.grasp_r - task.max_step * 0.5
                    and not in_approach_zone and seg_long):
                if seg_risk[0] > self.risk_high or recent > self.dev_thresh:
                    new_wp = self._insert_refine(task, s, wp, depth=0)
                    if len(new_wp) > len(wp):
                        stats["inserted"] += len(new_wp) - len(wp)
                        if self.verbose:
                            print(f"    [refine] +{len(new_wp)-len(wp)} waypoints @seg_risk={seg_risk[0]:.2f}")
                    wp = list(new_wp)
                    seg_risk = [0.0] * len(wp)
                    seg_origin = s[:2].copy()
                elif self.allow_prune and seg_risk[0] < 0.15 and recent < 0.5 * self.dev_thresh:
                    pruned = self._prune(task, s, wp)
                    if len(pruned) < len(wp):
                        stats["pruned"] += 1
                        if self.verbose:
                            print(f"    [prune] -1 waypoint (low risk)")
                    wp = list(pruned)
                    seg_risk = [0.0] * len(wp)
                    seg_origin = s[:2].copy()
            if (self.allow_replan and len(dev_hist) >= self.dev_window
                    and (recent > 2.5 * self.dev_thresh or dev > 2.5 * self.dev_thresh)):
                wp_new, name = self._replan(task, s)
                wp = list(np.asarray(wp_new)[1:]) if len(wp_new) > 1 else []
                stats["wp_replan"] += len(wp)
                seg_risk = [0.0] * len(wp)
                seg_origin = s[:2].copy()
                stats["replans"] += 1
                dev_hist = []
                if self.verbose:
                    print(f"    [replan] deviation={recent:.3f} → {name}")
            # 空路径兜底：直奔目标
            if len(wp) == 0 and not done:
                wp = [np.asarray(task.goal, float)]
                seg_risk = [0.0]

        if not done:
            info = {"fail_reason": "executor_timeout"}
        return {
            "success": bool(success),
            "steps": step,
            "traj": np.array(traj),
            "obj_traj": np.array(env.obj_traj),
            "info": info,
            "wp_scheduled": (stats["wp_initial"] + stats["inserted"]
                             - stats["pruned"] + stats["wp_replan"]),
            **stats,
        }
