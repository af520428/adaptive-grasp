# -*- coding: utf-8 -*-
"""2D 平面「接近-抓取-搬运」轻量仿真环境。

任务结构（长时程、多阶段、含接触风险）：
  phase 0 接近:  夹爪 start -> 物体附近
  phase 1 抓取:  进入抓取半径后自动尝试，成功率取决于接近方向与障碍遮挡
  phase 2 搬运:  物体随夹爪移动（带滞后/噪声），物体撞障碍或超时即失败
  终止:          物体到达 goal 半径内=成功；碰撞/抓取失败/超时=失败

该环境充当"真世界"，世界模型在它上面学习并做想象推演，
因此刻意保持动力学简单但失败模式丰富（遮挡抓取、窄通道、噪声扰动）。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


@dataclass
class Task:
    """一个具体任务实例：新颖起终点=改 start/goal，新颖环境=改 obstacles。

    几何协议字段默认=2D 常量；3D 适配器（grasp3d）以米制覆写，
    算法栈统一读 task 字段，两层共用同一套规划/执行/世界模型代码。
    """
    start: Tuple[float, float]
    obj: Tuple[float, float]
    goal: Tuple[float, float]
    obstacles: List[Tuple[float, float, float]] = field(default_factory=list)
    gripper_r: float = 0.06
    obj_r: float = 0.10
    grasp_r: float = 0.14
    goal_r: float = 0.12
    max_step: float = 0.08
    obstacle_h: float = 0.16   # 仅 3D 层使用：障碍立柱高度（米）
    rigid_carry: bool = False  # 3D 摩擦夹持=刚体随动（Δobj≡Δee）；2D 保持一阶滞后
    bounds: Tuple[Tuple[float, float], Tuple[float, float]] = ((0.0, 0.0), (1.0, 1.0))


@dataclass
class StepResult:
    obs: np.ndarray          # 原始状态 [gx, gy, ox, oy, hold]
    reward: float
    done: bool
    success: bool
    info: dict


def task_state_features(task: Task, s: np.ndarray) -> np.ndarray:
    """关系化特征：全部以相对量表达，跨起终点/环境可迁移（供世界模型想象推演用）。"""
    gx, gy, ox, oy, hold = s
    g = np.array([gx, gy]); o = np.array([ox, oy])
    goal = np.array(task.goal)
    rel_obj = (o - g)
    rel_goal = (goal - g)
    rel_goal_obj = (goal - o)

    def near(p):
        if not task.obstacles:
            return np.array([0.0, 0.0, 1.0, 0.0])
        best = min(task.obstacles,
                   key=lambda c: np.linalg.norm(p - np.array([c[0], c[1]])) - c[2])
        v = np.array([best[0], best[1]]) - p
        d = np.linalg.norm(v) - best[2]
        u = v / max(np.linalg.norm(v), 1e-9)
        return np.array([d, best[2], u[0], u[1]])

    return np.concatenate([
        rel_obj, rel_goal, rel_goal_obj, [hold],
        near(g), near(o),
    ])  # dim = 2+2+2+1+4+4 = 15


def seg_circle_hit(p0, p1, c, r) -> bool:
    """线段 p0->p1 是否与圆 (c, r) 相交。"""
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float); c = np.asarray(c, float)
    d = p1 - p0
    L2 = float(d @ d)
    if L2 < 1e-12:
        return float(np.linalg.norm(p0 - c)) <= r
    t = float(np.clip(((c - p0) @ d) / L2, 0.0, 1.0))
    return float(np.linalg.norm(p0 + t * d - c)) <= r


def validate_task(task: Task) -> bool:
    """任务合法性：起点/物体/目标及物体-障碍间不得重叠。"""
    pts = [("start", task.start), ("obj", task.obj), ("goal", task.goal)]
    (lox, loy), (hix, hiy) = task.bounds
    for name, p in pts:
        p = np.asarray(p, float)
        if not (lox <= p[0] <= hix and loy <= p[1] <= hiy):
            return False
        for (cx, cy, r) in task.obstacles:
            rr = r + (task.obj_r if name == "obj" else task.gripper_r) + 0.01
            if name != "obj" and np.linalg.norm(p - np.array([cx, cy])) < rr:
                return False
    o = np.asarray(task.obj, float)
    for (cx, cy, r) in task.obstacles:
        if np.linalg.norm(o - np.array([cx, cy])) < r + task.obj_r + 0.01:
            return False
    # 障碍之间互不重叠
    for i in range(len(task.obstacles)):
        for j in range(i + 1, len(task.obstacles)):
            a, b = task.obstacles[i], task.obstacles[j]
            if np.linalg.norm(np.array(a[:2]) - np.array(b[:2])) < a[2] + b[2] + 0.02:
                return False
    return True


class Grasp2DEnv:
    """面向算法验证的抓取-搬运环境（维度小、可大量并行想象推演）。"""

    GRIPPER_R = 0.06
    OBJ_R = 0.10
    GRASP_R = 0.14        # 进入该半径触发抓取尝试
    GOAL_R = 0.12
    MAX_STEP = 0.08       # 单步最大位移（世界单位/step）

    def __init__(self, task: Task, seed: int = 0, noise_std: float = 0.004,
                 max_steps: int = 400, grasp_base_p: float = 0.9, kicks=None):
        self.task = task
        self.rng = np.random.default_rng(seed)
        self.noise_std = noise_std
        self.max_steps = max_steps
        self.grasp_base_p = grasp_base_p
        self.kicks = list(kicks or [])   # [(step, dx, dy)] 外部扰动（碰撞/人为踢动）
        self._sync_geo()
        self.reset()

    def _sync_geo(self):
        self.GRIPPER_R = self.task.gripper_r
        self.OBJ_R = self.task.obj_r
        self.GRASP_R = self.task.grasp_r
        self.GOAL_R = self.task.goal_r
        self.MAX_STEP = self.task.max_step

    # ---------- 生命周期 ----------
    def reset(self, task: Optional[Task] = None):
        if task is not None:
            self.task = task
            self._sync_geo()
        self.gripper = np.array(self.task.start, float)
        self.obj = np.array(self.task.obj, float)
        self.holding = False
        self.t = 0
        self.last_move_dir = np.zeros(2)
        self.traj = [self.gripper.copy()]
        self.obj_traj = [self.obj.copy()]
        return self.state()

    def state(self) -> np.ndarray:
        return np.array([*self.gripper, *self.obj, 1.0 if self.holding else 0.0])

    # ---------- 几何查询 ----------
    def clearance(self, p: np.ndarray) -> float:
        """点到所有障碍的最小表面距离（负=已侵入）。"""
        if not self.task.obstacles:
            return 1.0
        ds = [np.linalg.norm(p[:2] - np.array([c[0], c[1]])) - c[2] for c in self.task.obstacles]
        return float(min(ds))

    def blocked_ratio(self, p0, p1) -> float:
        """p0->p1 走廊被障碍遮挡的比例（粗粒度，用于抓取质量）。"""
        if not self.task.obstacles:
            return 0.0
        blocked = 0
        n = 8
        for i in range(1, n + 1):
            q = p0 + (p1 - p0) * i / n
            blocked += int(self.clearance(q) < 0.03)
        return blocked / n

    # ---------- 主循环 ----------
    def step(self, action: np.ndarray) -> StepResult:
        """action: 2D 期望位移（会按 MAX_STEP 截断并叠加噪声）。"""
        info: dict = {"phase": 2 if self.holding else 0}
        a = np.asarray(action, float).reshape(2)
        norm = np.linalg.norm(a)
        if norm > self.MAX_STEP:
            a = a / norm * self.MAX_STEP
        a = a + self.rng.normal(0, self.noise_std, 2)

        old_g = self.gripper.copy()
        new_g = self.gripper + a

        # 夹爪与障碍碰撞
        for (cx, cy, r) in self.task.obstacles:
            if seg_circle_hit(old_g, new_g, (cx, cy), r + self.GRIPPER_R):
                info["fail_reason"] = "gripper_collision"
                return StepResult(self.state(), -1.0, True, False, info)

        self.gripper = new_g
        move = self.gripper - old_g
        if np.linalg.norm(move) > 1e-9:
            self.last_move_dir = move / np.linalg.norm(move)

        # 抓取尝试：接近阶段一旦进入抓取半径即触发
        if not self.holding and np.linalg.norm(self.gripper - self.obj) < self.GRASP_R:
            p = self._grasp_prob()
            info["grasp_attempt_p"] = p
            if self.rng.random() < p:
                self.holding = True
                info["phase"] = 2
            else:
                info["fail_reason"] = "grasp_failure"
                return StepResult(self.state(), -1.0, True, False, info)

        if self.holding:
            # 物体以一阶滞后跟随夹爪
            old_obj = self.obj.copy()
            self.obj = self.obj + (self.gripper - self.obj) * 0.55
            self.obj = self.obj + self.rng.normal(0, self.noise_std * 0.5, 2)
            for (cx, cy, r) in self.task.obstacles:
                if seg_circle_hit(old_obj, self.obj, (cx, cy), r + self.OBJ_R):
                    info["fail_reason"] = "object_collision"
                    return StepResult(self.state(), -1.0, True, False, info)
            if np.linalg.norm(self.obj - self.task.goal) < self.GOAL_R:
                info["fail_reason"] = None
                return StepResult(self.state(), 1.0, True, True, info)

        # 外部踢扰动：在结算后的状态上瞬移物体，并把物体投影出障碍（保证可恢复）
        for (k, dx, dy) in self.kicks:
            if self.t == k:
                self.obj = self.obj + np.array([dx, dy])
                for (cx, cy, r) in self.task.obstacles:
                    d = self.obj - np.array([cx, cy])
                    nd = np.linalg.norm(d)
                    rr = r + self.OBJ_R + 0.005
                    if nd < rr:
                        self.obj = np.array([cx, cy]) + d / max(nd, 1e-9) * rr
                self.obj = np.clip(self.obj, 0.01, 0.99)

        self.t += 1
        self.traj.append(self.gripper.copy())
        self.obj_traj.append(self.obj.copy())
        if self.t >= self.max_steps:
            info["fail_reason"] = "timeout"
            return StepResult(self.state(), -0.1, True, False, info)
        return StepResult(self.state(), 0.0, False, False, info)

    def _grasp_prob(self) -> float:
        """抓取质量：接近方向是否顶障碍。遮挡越重、越斜插，成功率越低。"""
        blocked = self.blocked_ratio(self.obj, self.obj - self.last_move_dir * 0.3)
        align = float(self.last_move_dir @ (self.obj - self.gripper) /
                      max(np.linalg.norm(self.obj - self.gripper), 1e-9))
        p = self.grasp_base_p - 0.55 * blocked - 0.2 * max(0.0, -align)
        return float(np.clip(p, 0.05, 0.98))

    # ---------- 给世界模型 / 规划器的特征 ----------
    def state_features(self, s: np.ndarray) -> np.ndarray:
        return task_state_features(self.task, s)

    FEAT_DIM = 15

    # ---------- 可视化 ----------
    def render(self, traj=None, obj_traj=None, title=""):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(5, 5))
        for (cx, cy, r) in self.task.obstacles:
            ax.add_patch(plt.Circle((cx, cy), r, color="#8899aa", zorder=1))
        ax.add_patch(plt.Circle(self.task.goal, self.GOAL_R, color="#7fbf7f", alpha=0.4, zorder=1))
        ax.add_patch(plt.Circle(self.obj, self.OBJ_R, color="#e8a33d", zorder=3))
        if traj is not None:
            traj = np.asarray(traj)
            ax.plot(traj[:, 0], traj[:, 1], "-", color="#3355cc", lw=1.2, zorder=2)
            ax.plot(traj[::10, 0], traj[::10, 1], ".", color="#3355cc", ms=3, zorder=2)
        if obj_traj is not None:
            obj_traj = np.asarray(obj_traj)
            ax.plot(obj_traj[:, 0], obj_traj[:, 1], "--", color="#cc4444", lw=1.0, zorder=2)
        ax.add_patch(plt.Circle(self.gripper, self.GRIPPER_R, color="#3355cc", zorder=4))
        ax.set_xlim(-0.1, 1.1); ax.set_ylim(-0.1, 1.1); ax.set_aspect("equal")
        ax.set_title(title, fontsize=9)
        return fig, ax
