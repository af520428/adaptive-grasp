# -*- coding: utf-8 -*-
"""任务布局生成器：合法场景（障碍互不重叠、物体/起终点净空）+ 训练/测试划分。

train_layouts：A→B 经验任务（物体在左半区，目标在右上区）；
novel_layouts：新颖 A→C（起终点都偏离训练分布）+ 陌生环境（障碍位置改变）。
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .grasp2d import Task, validate_task


def _sample_obstacles(rng, n, r_range=(0.08, 0.15),
                      band=((0.25, 0.75), (0.2, 0.8))) -> List[Tuple[float, float, float]]:
    obs = []
    tries = 0
    while len(obs) < n and tries < 400:
        tries += 1
        cx = rng.uniform(*band[0]); cy = rng.uniform(*band[1])
        r = rng.uniform(*r_range)
        ok = all(np.hypot(cx - x, cy - y) > r + rr + 0.05 for (x, y, rr) in obs)
        if ok:
            obs.append((cx, cy, r))
    return obs


def _clear_of(p, obs, margin) -> bool:
    return all(np.hypot(p[0] - c, p[1] - y) > r + margin for (c, y, r) in obs)


def make_layout(rng, *, n_obs=2, start_box=((0.03, 0.18), (0.03, 0.25)),
                obj_box=((0.30, 0.55), (0.30, 0.62)), goal_box=((0.78, 0.95), (0.70, 0.95)),
                max_tries=300) -> Task:
    for _ in range(max_tries):
        obs = _sample_obstacles(rng, n_obs)
        start = (rng.uniform(*start_box[0]), rng.uniform(*start_box[1]))
        obj = (rng.uniform(*obj_box[0]), rng.uniform(*obj_box[1]))
        goal = (rng.uniform(*goal_box[0]), rng.uniform(*goal_box[1]))
        t = Task(start, obj, goal, obs)
        if validate_task(t) and _clear_of(start, obs, 0.10) and _clear_of(obj, obs, 0.14) \
                and _clear_of(goal, obs, 0.14):
            return t
    raise RuntimeError("layout sampling failed")


def train_layouts(n=8, seed=11) -> List[Task]:
    """经验任务 A→B：固定分布（物体中部偏左，目标右上）。"""
    rng = np.random.default_rng(seed)
    return [make_layout(rng, n_obs=2) for _ in range(n)]


def novel_layouts(n=8, seed=77, familiar=True) -> List[Task]:
    """新颖 A–C 测试：起终点偏离训练分布；familiar=False 时障碍也重排（陌生环境）。"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        if familiar:
            t = make_layout(rng, n_obs=2,
                            start_box=((0.55, 0.72), (0.05, 0.30)),
                            obj_box=((0.10, 0.45), (0.55, 0.85)),
                            goal_box=((0.05, 0.35), (0.05, 0.25)))
        else:
            t = make_layout(rng, n_obs=3,
                            start_box=((0.60, 0.90), (0.05, 0.30)),
                            obj_box=((0.20, 0.60), (0.55, 0.90)),
                            goal_box=((0.05, 0.30), (0.05, 0.30)))
        out.append(t)
    return out
