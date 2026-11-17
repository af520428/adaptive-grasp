# -*- coding: utf-8 -*-
"""E2b-3D：MuJoCo 真实接触物理层的踢扰动恢复配对实验。

踢击以物理一致初速施加（v=sqrt(2*mu*g*d)，滑行距离≈d，见 grasp3d.step），
非 2D 瞬移。两策略同 seed 同 kicks 配对，精确 McNemar + Wilson95。
运行: PYTHONPATH=. python run_e2b_3d.py [--n-seeds 40]
"""
import argparse
import json
import os
import time

import numpy as np

from adaptive_grasp.envs.grasp3d import GEO3D, Grasp3DEnv
from adaptive_grasp.experiments.e2b_disturbance import mcnemar_exact_p, wilson
from adaptive_grasp.exec.executor import AdaptiveExecutor
from adaptive_grasp.models.world_model import WorldModelEnsemble
from adaptive_grasp.planning.candidates import generate_candidates
from adaptive_grasp.planning.selector import select_best
from run_3d_train import layouts

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def make_kicks3d(seed, task, prob=0.9, mag=(0.03, 0.08)):
    """90% episode 在第 18~40 步（多为夹持搬运期）被踢向最近目标侧障碍阴影区。"""
    r = np.random.default_rng(seed)
    if r.random() > prob or not task.obstacles:
        return []
    step = int(r.integers(18, 40))
    obs = min(task.obstacles,
              key=lambda c: np.linalg.norm(np.asarray(task.goal) - np.array(c[:2])))
    u = np.array(obs[:2]) - np.asarray(task.goal) + r.normal(0, 0.15, 2)
    u = u / max(np.linalg.norm(u), 1e-9)
    m = r.uniform(*mag)
    return [(step, float(u[0] * m), float(u[1] * m))]


def run(n_seeds=40):
    t0 = time.time()
    wm = WorldModelEnsemble.load(os.path.join(RESULTS, "wm3d.npz"))
    tasks = layouts(88, 4, True)
    dev = GEO3D["max_step"] * 0.5625
    bits_a, bits_f = [], []
    steps = {"adaptive": 0, "fixed_sparse": 0}
    replans = 0.0
    for ti, task in enumerate(tasks):
        cands = generate_candidates(task, seed=2)
        env0 = Grasp3DEnv(task, seed=0)
        s0 = env0.state()
        best, _ = select_best(wm, task, cands, s0)
        for ep in range(n_seeds):
            kicks = make_kicks3d(500 + 13 * ep + ti, task)
            seed = 700 + 13 * ep + ti
            ra = AdaptiveExecutor(wm, dev_thresh=dev).execute(
                Grasp3DEnv(task, seed=seed, kicks=kicks), best["waypoints"],
                best["seg_risk"])
            exf = AdaptiveExecutor(wm, risk_high=9, dev_thresh=9,
                                   allow_prune=False, allow_replan=False)
            rs = exf.execute(Grasp3DEnv(task, seed=seed, kicks=kicks),
                             best["waypoints"], [0] * len(best["waypoints"]))
            bits_a.append(int(ra["success"]))
            bits_f.append(int(rs["success"]))
            steps["adaptive"] += ra["steps"]
            steps["fixed_sparse"] += rs["steps"]
            replans += ra.get("replans", 0)
        print(f"[task{ti}] done {time.time()-t0:.0f}s", flush=True)
    n = len(bits_a)
    b = sum(1 for x, y in zip(bits_a, bits_f) if x and not y)
    c = sum(1 for x, y in zip(bits_a, bits_f) if y and not x)
    p_m = mcnemar_exact_p(b, c)
    out = {"layer": "mujoco3d_friction", "n_per_group": n, "n_tasks": len(tasks),
           "n_seeds_per_task": n_seeds,
           "protocol": "paired seeds+kicks (physical impulse v=sqrt(2*mu*g*d)); "
                       "McNemar exact; Wilson95"}
    for k, bits in (("adaptive", bits_a), ("fixed_sparse", bits_f)):
        p_ = sum(bits) / n
        lo, hi = wilson(p_, n)
        out[k] = {"succ": round(p_, 3), "ci95": [round(lo, 3), round(hi, 3)],
                  "mean_steps": round(steps[k] / n, 1)}
    out["paired"] = {"b_adaptive_only": b, "c_fixed_only": c,
                     "mcnemar_p": round(p_m, 4), "significant_0.05": bool(p_m < 0.05)}
    out["adaptive_replan_rate_per_ep"] = round(replans / n, 2)
    out["wall_time_s"] = round(time.time() - t0, 1)
    print(f"\n=== E2b-3D 踢扰动（配对，n={n}/组） ===")
    for k in ("adaptive", "fixed_sparse"):
        v = out[k]
        print(f"  {k:<14} succ={v['succ']:.3f} ci95={v['ci95']} steps={v['mean_steps']}")
    print(f"  配对不一致: adaptive独赢 {b} / fixed独赢 {c}  McNemar p={p_m:.4f} "
          f"→ {'显著' if p_m < 0.05 else '不显著'}")
    with open(os.path.join(RESULTS, "metrics_e2b_3d.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[done] results/metrics_e2b_3d.json ({time.time()-t0:.0f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=40)
    run(n_seeds=ap.parse_args().n_seeds)