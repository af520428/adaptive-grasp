# -*- coding: utf-8 -*-
"""E-AWE-3D：已发表外部基线 AWE（Automatic Waypoint Extraction, Shi et al. CoRL 2023,
arXiv:2307.14326）vs 本文在线自适应执行器，MuJoCo 真实接触物理层配对踢扰动实验。

公平对比（端到端两条管线，同任务/同种子/同踢扰动配对，McNemar 精确 + Wilson95）：
  · AWE-static：对同一任务的干净示范轨迹用 AWE 原版 dp_waypoint_selection（pos_only）
    抽「几何重建误差<阈值的最少路点」，再开环执行（路点固定、无在线适应——AWE 本质）。
  · adaptive：本文 select_best 候选路点 + AdaptiveExecutor 在线插点/剪枝/重规划。
AWE 算法逐字移植自 D:\\Arvix\\awe-master（见 adaptive_grasp/baselines/awe.py，已与原版
dp+greedy 逐位互验 0 失配）。AWE 静态路点更少是其长处；本文主张是「扰动下在线适应」，
故诚实报告点数差异，不主张更少点。

运行: PYTHONPATH=. python run_awe_3d.py [--n-seeds 40] [--tau 0.01]
"""
import argparse
import json
import os
import time

import numpy as np

from adaptive_grasp.baselines import awe
from adaptive_grasp.envs.grasp3d import GEO3D, Grasp3DEnv
from adaptive_grasp.experiments.e2b_disturbance import mcnemar_exact_p, wilson
from adaptive_grasp.exec.executor import AdaptiveExecutor
from adaptive_grasp.models.world_model import WorldModelEnsemble
from adaptive_grasp.planning.candidates import generate_candidates
from adaptive_grasp.planning.selector import select_best
from run_3d_train import layouts
from run_e2b_3d import make_kicks3d

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def awe_waypoints_from_demo(demo_xy, tau, method="dp"):
    """AWE 原版抽路点索引 → 路点 XY；保证含起点与终点。"""
    idx = awe.extract_waypoints(demo_xy, tau, method=method)
    idx = sorted(set([0] + list(idx) + [len(demo_xy) - 1]))
    return demo_xy[idx], idx


def run(n_seeds=40, tau=0.01, method="dp"):
    t0 = time.time()
    wm = WorldModelEnsemble.load(os.path.join(RESULTS, "wm3d.npz"))
    tasks = layouts(88, 4, True)
    dev = GEO3D["max_step"] * 0.5625
    bits_a, bits_w = [], []
    steps = {"adaptive": 0, "awe_static": 0}
    wp_counts = {"adaptive": [], "awe_static": []}
    replans = 0.0
    for ti, task in enumerate(tasks):
        cands = generate_candidates(task, seed=2)
        env0 = Grasp3DEnv(task, seed=0)
        s0 = env0.state()
        best, _ = select_best(wm, task, cands, s0)
        # 干净示范（无踢）→ AWE 抽路点
        demo = AdaptiveExecutor(wm, dev_thresh=dev).execute(
            Grasp3DEnv(task, seed=0), best["waypoints"], best["seg_risk"])
        demo_xy = demo["traj"][:, :2]
        awe_wp, awe_idx = awe_waypoints_from_demo(demo_xy, tau, method)
        wp_counts["adaptive"].append(len(best["waypoints"]))
        wp_counts["awe_static"].append(len(awe_wp))
        for ep in range(n_seeds):
            kicks = make_kicks3d(500 + 13 * ep + ti, task)
            seed = 700 + 13 * ep + ti
            ra = AdaptiveExecutor(wm, dev_thresh=dev).execute(
                Grasp3DEnv(task, seed=seed, kicks=kicks), best["waypoints"],
                best["seg_risk"])
            exw = AdaptiveExecutor(wm, risk_high=9, dev_thresh=9,
                                   allow_prune=False, allow_replan=False)
            rw = exw.execute(Grasp3DEnv(task, seed=seed, kicks=kicks),
                             awe_wp, [0] * len(awe_wp))
            bits_a.append(int(ra["success"]))
            bits_w.append(int(rw["success"]))
            steps["adaptive"] += ra["steps"]
            steps["awe_static"] += rw["steps"]
            replans += ra.get("replans", 0)
        print(f"[task{ti}] demo_succ={demo['success']} awe_wp={len(awe_wp)} "
              f"adaptive_wp={len(best['waypoints'])} done {time.time()-t0:.0f}s", flush=True)
    n = len(bits_a)
    b = sum(1 for x, y in zip(bits_a, bits_w) if x and not y)
    c = sum(1 for x, y in zip(bits_a, bits_w) if y and not x)
    p_m = mcnemar_exact_p(b, c)
    out = {"layer": "mujoco3d_friction", "baseline": "AWE (Shi et al. CoRL 2023, "
           "arXiv:2307.14326) dp_waypoint_selection pos_only, verbatim port",
           "err_threshold": tau, "awe_method": method,
           "n_per_group": n, "n_tasks": len(tasks), "n_seeds_per_task": n_seeds,
           "protocol": "paired seeds+kicks; AWE static open-loop vs adaptive online; "
                       "McNemar exact; Wilson95"}
    for k, bits in (("adaptive", bits_a), ("awe_static", bits_w)):
        p_ = sum(bits) / n
        lo, hi = wilson(p_, n)
        out[k] = {"succ": round(p_, 3), "ci95": [round(lo, 3), round(hi, 3)],
                  "mean_steps": round(steps[k] / n, 1),
                  "mean_waypoints": round(float(np.mean(wp_counts[k])), 2)}
    out["paired"] = {"b_adaptive_only": b, "c_awe_only": c,
                     "mcnemar_p": round(p_m, 4), "significant_0.05": bool(p_m < 0.05)}
    out["adaptive_replan_rate_per_ep"] = round(replans / n, 2)
    out["wall_time_s"] = round(time.time() - t0, 1)
    print(f"\n=== E-AWE-3D（AWE 静态 vs 自适应，配对 n={n}/组，tau={tau}） ===")
    for k in ("adaptive", "awe_static"):
        v = out[k]
        print(f"  {k:<12} succ={v['succ']:.3f} ci95={v['ci95']} "
              f"wp={v['mean_waypoints']} steps={v['mean_steps']}")
    print(f"  配对不一致: adaptive独赢 {b} / AWE独赢 {c}  McNemar p={p_m:.4f} "
          f"→ {'显著' if p_m < 0.05 else '不显著'}")
    with open(os.path.join(RESULTS, "metrics_awe_3d.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[done] results/metrics_awe_3d.json ({time.time()-t0:.0f}s)")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=40)
    ap.add_argument("--tau", type=float, default=0.01)
    ap.add_argument("--method", default="dp", choices=["dp", "greedy"])
    a = ap.parse_args()
    run(n_seeds=a.n_seeds, tau=a.tau, method=a.method)