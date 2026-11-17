# -*- coding: utf-8 -*-
"""E3b-3D 密封墙判决实验：MuJoCo 真实接触物理层复现「经验救活栅格无解任务」。

训练墙缺口 0.13m（栅格可通过）→ scratch 可解、经验可积累；
测试墙缺口 0.075m（栅格不可通过、物理可通过）+ 0.025m 封边链（全通道密封）。
运行: PYTHONPATH=. python run_e3b_3d.py
"""
import json
import os
import time

from adaptive_grasp.envs.grasp3d import GEO3D, Grasp3DEnv
from adaptive_grasp.envs.hard_layouts import wall3d_test_layouts, wall3d_train_layouts
from adaptive_grasp.experiments.run_all import e3_transfer
from adaptive_grasp.models.world_model import WorldModelEnsemble


def main():
    t0 = time.time()
    wm = WorldModelEnsemble.load(os.path.join("results", "wm3d.npz"))
    out = e3_transfer(wm, wall3d_train_layouts(4, 21), wall3d_test_layouts(4, 33), [],
                      n_seeds=3,
                      env_factory=lambda t, sd: Grasp3DEnv(t, seed=sd),
                      dev_thresh=GEO3D["max_step"] * 0.5625)
    out["layer"] = "mujoco3d_friction"
    out["wall_time_s"] = round(time.time() - t0, 1)
    print("\n=== E3b-3D 密封墙（n=12/格，Wilson95） ===")
    for k, v in out["modes"].items():
        print(f"  {k:<32} succ={v['succ']:.2f} ci95={v['ci95']} "
              f"steps={v['mean_steps']}")
    print(f"graph: {out['train_graph_stats']} -> {out['final_graph_stats']}")
    with open(os.path.join("results", "metrics_e3b_3d.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print(f"[done] results/metrics_e3b_3d.json ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()