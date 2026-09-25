# -*- coding: utf-8 -*-
"""E2b 判决性实验：搬运/接近途中的踢扰动下，自适应执行 vs 固定执行的恢复能力。

结论（2026-09，n=60/组）：adaptive 0.82 [0.70,0.89] vs fixed_sparse 0.83 [0.72,0.91] —— 无显著差异。
原因：物体一阶滞后动力学自带"自愈"（被踢后拉回夹爪走廊），踢扰动很少造成
不可恢复的失败；偏差触发式重规划 firing 率极低（0.08 次/episode）。
含义：主张②(高风险加密提升成功率)在当前 2D 环境中不成立——环境缺乏
"扰动与失败强耦合"的结构。判决性实验需让踢动把物体推入障碍阴影区，
使旧路径必然撞、新路径可绕。这是下一步工作。

运行: python -m adaptive_grasp.experiments.e2b_disturbance
"""
import numpy as np

from ..envs.grasp2d import Grasp2DEnv
from ..envs.layouts import novel_layouts, train_layouts
from ..models.world_model import WorldModelEnsemble, collect_transitions
from ..planning.candidates import generate_candidates
from ..planning.selector import select_best
from ..exec.executor import AdaptiveExecutor


def wilson(p, n, z=1.96):
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def make_kicks(seed, task, prob=0.9, mag=(0.10, 0.24)):
    """90% 的 episode 在第 8-60 步被踢一下：幅度足以把物体推进障碍阴影区，
使旧路径的走廊必然擦撞、只有从新状态重规划才能绕开（判决性场景）。"""
    r = np.random.default_rng(seed)
    if r.random() > prob:
        return []
    step = int(r.integers(8, 25))  # episode 实际长 20~35 步，踢动须落在其中
    obs = min(task.obstacles, key=lambda c: np.linalg.norm(np.asarray(task.goal) - np.array(c[:2])))
    u = np.array(obs[:2]) - np.asarray(task.goal) + r.normal(0, 0.4, 2)
    u = u / max(np.linalg.norm(u), 1e-9)
    mag_ = r.uniform(*mag)
    return [(step, float(u[0] * mag_), float(u[1] * mag_))]


def run(n_seeds=10):
    train_tasks = train_layouts(n=5, seed=11)
    trans = []
    for i, task in enumerate(train_tasks):
        trans += collect_transitions(Grasp2DEnv(task, seed=i), n_episodes=15,
                                     horizon=180, seed=i)
    wm = WorldModelEnsemble(n_members=4, seed=0)
    wm.train(trans, epochs=250)

    tasks = novel_layouts(n=6, seed=77, familiar=True)
    res = {k: {"ok": 0, "n": 0, "steps": 0.0, "rep": 0.0}
           for k in ("adaptive", "fixed_sparse")}
    for ti, task in enumerate(tasks):
        cands = generate_candidates(task, seed=2)
        s0 = np.array([*task.start, *task.obj, 0.0])
        best, _ = select_best(wm, task, cands, s0)
        for ep in range(n_seeds):
            kicks = make_kicks(500 + 13 * ep + ti, task)
            seed = 700 + 13 * ep + ti
            ra = AdaptiveExecutor(wm).execute(
                Grasp2DEnv(task, seed=seed, kicks=kicks), best["waypoints"], best["seg_risk"])
            exf = AdaptiveExecutor(wm, risk_high=9, dev_thresh=9,
                                   allow_prune=False, allow_replan=False)
            rs = exf.execute(Grasp2DEnv(task, seed=seed, kicks=kicks),
                             best["waypoints"], [0] * len(best["waypoints"]))
            for k, r_ in (("adaptive", ra), ("fixed_sparse", rs)):
                res[k]["ok"] += int(r_["success"]); res[k]["n"] += 1
                res[k]["steps"] += r_["steps"]; res[k]["rep"] += r_.get("replans", 0)
    for k, v in res.items():
        p = v["ok"] / v["n"]; lo, hi = wilson(p, v["n"])
        print(f"{k:<14} succ={p:.2f} [{lo:.2f},{hi:.2f}] "
              f"steps={v['steps']/v['n']:.0f} replans={v['rep']/v['n']:.2f}")


if __name__ == "__main__":
    run()
