# -*- coding: utf-8 -*-
"""E3b 密封墙判决实验（HANDOFF 下一步第 2 项）。

e3_transfer(wm, wall_train_layouts(6,21), wall_test_layouts(6,33), [], n_seeds=5)
结果写 results/metrics_e3b.json。运行: python run_e3b.py
"""
import json
import os
import pickle

from adaptive_grasp.envs.hard_layouts import wall_test_layouts, wall_train_layouts
from adaptive_grasp.experiments.run_all import e3_transfer


def main():
    with open(os.path.join("results", "_wm_wall_6_21.pkl"), "rb") as f:
        wm = pickle.load(f)
    out = e3_transfer(wm, wall_train_layouts(6, 21), wall_test_layouts(6, 33), [],
                      n_seeds=5)
    print("\n=== E3b 密封墙（n=30/格，Wilson95） ===")
    for k, v in out["modes"].items():
        print(f"  {k:<32} succ={v['succ']:.2f} ci95={v['ci95']} "
              f"steps={v['mean_steps']}")
    print(f"graph: {out['train_graph_stats']} -> {out['final_graph_stats']}")
    with open(os.path.join("results", "metrics_e3b.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=float)
    print("[done] results/metrics_e3b.json")


if __name__ == "__main__":
    main()
