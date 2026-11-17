# -*- coding: utf-8 -*-
"""硬场景布局：带缺口的墙。

结构：一面双圆构成的墙横在「物体→目标」搬运段中点，墙上有一个缺口。
  · 训练墙缺口宽 0.34（A* 膨胀栅格可通过）→ scratch 能解决、经验可积累；
  · 测试墙缺口宽 0.28 —— 真实可通过（物体半径 0.10，边缘净空 0.04），
    但窄于 A* 栅格膨胀阈值 0.30 → scratch 的搜索与修复通道全部失效；
  · 缺口沿墙向的偏移在训练/测试间独立随机 → 写死骨架记不住位置。
能通过测试墙的唯一方式：「经验标记此处需穿越结构 + 落地时用场景分析找到缺口」。
"""
from __future__ import annotations

import numpy as np

from .grasp2d import Task, validate_task

R = 0.13           # 墙体圆半径
TRAIN_GAP = 0.34   # 训练缺口（栅格可通过）
TEST_GAP = 0.28    # 测试缺口（真实可通过、栅格不可通过）


def _wall_task(rng, gap: float, s_range) -> Task:
    """密封墙：内对圆留缺口，两侧圆链逐级加大直到越出边界，只留缺口可通行。"""
    for _ in range(300):
        obj = (rng.uniform(0.08, 0.22), rng.uniform(0.10, 0.25))
        goal = (rng.uniform(0.80, 0.94), rng.uniform(0.10, 0.25))
        start = (rng.uniform(0.03, 0.15), rng.uniform(0.05, 0.20))
        chord = np.array(goal) - np.array(obj)
        u = chord / np.linalg.norm(chord)
        w = np.array([-u[1], u[0]])
        W = np.array(obj) + 0.5 * chord
        s = rng.uniform(*s_range)   # 恒正：缺口在弦上方且须落在 [0,1] 工作区内
        obs = []
        # 内对圆（缺口两侧）
        for sgn2 in (+1.0, -1.0):
            c = W + (s + sgn2 * (gap / 2 + R)) * w
            obs.append((float(c[0]), float(c[1]), R))
        # 封边圆链：边缘间隙 0.03，逐级加大半径直到越出 [0,1]^2
        r_prev, off_prev = R, gap / 2 + R
        radii = [0.14, 0.15, 0.17, 0.19]
        for k, r_cap in enumerate(radii):
            off = off_prev + r_prev + 0.03 + r_cap
            for sgn2 in (+1.0, -1.0):
                c = W + (s + sgn2 * off) * w
                obs.append((float(c[0]), float(c[1]), r_cap))
            r_prev, off_prev = r_cap, off
            if (W + (s + off + r_cap) * w)[1] > 1.2 and (W + (s - off - r_cap) * w)[1] < -0.2:
                break
        t = Task(start, obj, goal, obs)
        if validate_task(t):
            return t
    raise RuntimeError("wall layout failed")


def wall_train_layouts(n=6, seed=21) -> list:
    rng = np.random.default_rng(seed)
    return [_wall_task(rng, TRAIN_GAP, (0.02, 0.13)) for _ in range(n)]


def wall_test_layouts(n=6, seed=33) -> list:
    rng = np.random.default_rng(seed)
    return [_wall_task(rng, TEST_GAP, (0.45, 0.60)) for _ in range(n)]


# ---------------------------------------------------------------- 3D 密封墙
# 几何换算（占用膨胀 = max(obj_r,gripper_r)+max_step*0.625 = 0.0575）：
#   TRAIN_GAP3=0.13 > 2*0.0575=0.115 → 栅格可通过（scratch 可解、经验可积累）
#   TEST_GAP3=0.075 < 0.115 → 栅格不可通过；但 > 2*(obj_r+0.003)=0.048
#     → 线段修复通道可通过，且 > 闭合夹爪外宽 ~0.054 → 物理可通过
#   EDGE_GAP3=0.025 < 0.048 → 封边链栅格/线段均不可通过（且 > validate 的
#     0.02 重叠余量）；立方体宽 0.03 > 0.025 → 物理也密封
R3 = 0.035
TRAIN_GAP3 = 0.13
TEST_GAP3 = 0.075
EDGE_GAP3 = 0.025


def _wall3d_task(rng, gap: float, s_range) -> Task:
    from .grasp3d import GEO3D, reachable
    (lox, loy), (hix, hiy) = GEO3D["bounds"]
    for _ in range(300):
        obj = np.array([rng.uniform(-0.315, -0.27), rng.uniform(-0.19, -0.12)])
        goal = np.array([rng.uniform(-0.085, -0.04), rng.uniform(-0.19, -0.12)])
        start = np.array([rng.uniform(-0.33, -0.29), rng.uniform(-0.215, -0.145)])
        if not all(reachable(p, margin=0.04) for p in (start, obj, goal)):
            continue
        chord = goal - obj
        u = chord / np.linalg.norm(chord)
        w = np.array([-u[1], u[0]])
        W = obj + 0.5 * chord
        s = rng.uniform(*s_range)
        gc = W + s * w   # 缺口中心须在工作区内（留 0.03 边距）
        if not (lox + 0.03 < gc[0] < hix - 0.03 and loy + 0.03 < gc[1] < hiy - 0.03):
            continue
        obs = []
        for sgn in (+1.0, -1.0):
            c = W + (s + sgn * (gap / 2 + R3)) * w
            obs.append((float(c[0]), float(c[1]), R3))
        r_prev, off_prev = R3, gap / 2 + R3
        for r_cap in (0.038, 0.040, 0.046, 0.051):
            off = off_prev + r_prev + EDGE_GAP3 + r_cap
            for sgn in (+1.0, -1.0):
                c = W + (s + sgn * off) * w
                obs.append((float(c[0]), float(c[1]), r_cap))
            r_prev, off_prev = r_cap, off
            if (W + (s + off + r_cap) * w)[1] > 0.30 and (W + (s - off - r_cap) * w)[1] < -0.30:
                break
        t = Task(tuple(start), tuple(obj), tuple(goal), obs, **GEO3D)
        if validate_task(t):
            return t
    raise RuntimeError("wall3d layout failed")


def wall3d_train_layouts(n=4, seed=21) -> list:
    rng = np.random.default_rng(seed)
    return [_wall3d_task(rng, TRAIN_GAP3, (0.008, 0.045)) for _ in range(n)]


def wall3d_test_layouts(n=4, seed=33) -> list:
    rng = np.random.default_rng(seed)
    return [_wall3d_task(rng, TEST_GAP3, (0.10, 0.16)) for _ in range(n)]
