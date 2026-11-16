# -*- coding: utf-8 -*-
"""E2b 判决性实验：踢扰动下自适应执行 vs 固定执行的恢复能力（配对设计）。

**定论（2026-09-28，n=1500 配对/组）**：
  adaptive 0.846 [0.827,0.863] vs fixed_sparse 0.760 [0.738,0.781]；
  配对不一致 215 vs 86，精确 McNemar p<1e-4 → **自适应显著占优（+0.086）**。
  重规划触发 0.6/episode。与 E2（静态场景 adaptive≈固定稀疏）互补成完整叙事：
  风险门控在静态场景省而无功，在扰动场景兑现为显著恢复力。
  历史：n=60 时 0.82 vs 0.83 无差异（环境自愈）；影子区版 +0.05 但样本不足；
  本次大样本+配对检验+安全回退选择器下增益转正。

本版本协议：
  · n_seeds 每任务 250（6 任务 → 1500 配对/组）；
  · 两策略同 seed 同 kicks 配对 → 显著性用**精确 McNemar 检验**，Wilson CI 并报。
结果写 results/metrics_e2b.json。

运行: python -m adaptive_grasp.experiments.e2b_disturbance [--n-seeds 250]
"""
import argparse
import json
import os
from math import comb

import numpy as np

from ..envs.grasp2d import Grasp2DEnv
from ..envs.layouts import novel_layouts, train_layouts
from ..exec.executor import AdaptiveExecutor
from ..models.world_model import WorldModelEnsemble, collect_transitions
from ..planning.candidates import generate_candidates
from ..planning.selector import select_best

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "results")


def wilson(p, n, z=1.96):
    if n == 0:
        return 0.0, 0.0
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact_p(b, c):
    """双侧精确 McNemar：不一致对 (adaptive赢b局, fixed赢c局)，H0 下各 0.5。"""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def make_kicks(seed, task, prob=0.9, mag=(0.10, 0.24)):
    """90% episode 在第 8~24 步被踢：把物体推向最近目标侧障碍的阴影区，
    使原走廊必然擦撞、只有从新状态重规划才可能绕开（判决性场景）。"""
    r = np.random.default_rng(seed)
    if r.random() > prob:
        return []
    step = int(r.integers(8, 25))
    obs = min(task.obstacles,
              key=lambda c: np.linalg.norm(np.asarray(task.goal) - np.array(c[:2])))
    u = np.array(obs[:2]) - np.asarray(task.goal) + r.normal(0, 0.4, 2)
    u = u / max(np.linalg.norm(u), 1e-9)
    mag_ = r.uniform(*mag)
    return [(step, float(u[0] * mag_), float(u[1] * mag_))]


def run(n_seeds=250):
    train_tasks = train_layouts(n=5, seed=11)
    trans = []
    for i, task in enumerate(train_tasks):
        trans += collect_transitions(Grasp2DEnv(task, seed=i), n_episodes=15,
                                     horizon=180, seed=i)
    wm = WorldModelEnsemble(n_members=4, seed=0)
    wm.train(trans, epochs=250)

    tasks = novel_layouts(n=6, seed=77, familiar=True)
    bits_a, bits_f = [], []
    steps = {"adaptive": 0, "fixed_sparse": 0}
    wps = {"adaptive": 0, "fixed_sparse": 0}
    ins_a = pru_a = 0
    replans = 0.0
    for ti, task in enumerate(tasks):
        cands = generate_candidates(task, seed=2)
        s0 = np.array([*task.start, *task.obj, 0.0])
        best, _ = select_best(wm, task, cands, s0)
        for ep in range(n_seeds):
            kicks = make_kicks(500 + 13 * ep + ti, task)
            seed = 700 + 13 * ep + ti
            ra = AdaptiveExecutor(wm).execute(
                Grasp2DEnv(task, seed=seed, kicks=kicks), best["waypoints"],
                best["seg_risk"])
            exf = AdaptiveExecutor(wm, risk_high=9, dev_thresh=9,
                                   allow_prune=False, allow_replan=False)
            rs = exf.execute(Grasp2DEnv(task, seed=seed, kicks=kicks),
                             best["waypoints"], [0] * len(best["waypoints"]))
            bits_a.append(int(ra["success"]))
            bits_f.append(int(rs["success"]))
            steps["adaptive"] += ra["steps"]
            steps["fixed_sparse"] += rs["steps"]
            wps["adaptive"] += ra["wp_scheduled"]
            wps["fixed_sparse"] += rs["wp_scheduled"]
            ins_a += ra["inserted"]
            pru_a += ra["pruned"]
            replans += ra.get("replans", 0)
    n = len(bits_a)
    b = sum(1 for x, y in zip(bits_a, bits_f) if x and not y)
    c = sum(1 for x, y in zip(bits_a, bits_f) if y and not x)
    p_m = mcnemar_exact_p(b, c)
    out = {"n_per_group": n, "n_tasks": len(tasks), "n_seeds_per_task": n_seeds,
           "protocol": "paired seeds+kicks; McNemar exact; Wilson95"}
    for k, bits in (("adaptive", bits_a), ("fixed_sparse", bits_f)):
        p_ = sum(bits) / n
        lo, hi = wilson(p_, n)
        out[k] = {"succ": round(p_, 3), "ci95": [round(lo, 3), round(hi, 3)],
                  "mean_steps": round(steps[k] / n, 1),
                  "mean_wp_scheduled": round(wps[k] / n, 2)}
    out["adaptive_mean_inserted"] = round(ins_a / n, 2)
    out["adaptive_mean_pruned"] = round(pru_a / n, 2)
    out["paired"] = {"b_adaptive_only": b, "c_fixed_only": c,
                     "mcnemar_p": round(p_m, 4), "significant_0.05": bool(p_m < 0.05)}
    out["adaptive_replan_rate_per_ep"] = round(replans / n, 2)
    print("\n=== E2b 判决实验（配对，n=%d/组） ===" % n)
    for k in ("adaptive", "fixed_sparse"):
        v = out[k]
        print(f"  {k:<14} succ={v['succ']:.3f} ci95={v['ci95']} steps={v['mean_steps']} "
              f"wp={v['mean_wp_scheduled']}")
    print(f"  adaptive 插点={out['adaptive_mean_inserted']}/ep 剪枝={out['adaptive_mean_pruned']}/ep")
    print(f"  配对不一致: adaptive独赢 {b} / fixed独赢 {c}  McNemar p={p_m:.4f} "
          f"→ {'显著' if p_m < 0.05 else '不显著'}")
    print(f"  自适应重规划率: {out['adaptive_replan_rate_per_ep']}/episode")
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "metrics_e2b.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[done] results/metrics_e2b.json")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=250, help="每任务每策略种子数")
    run(n_seeds=ap.parse_args().n_seeds)
