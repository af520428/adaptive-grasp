# -*- coding: utf-8 -*-
"""E4 一致性验证：世界模型想象推演 vs 真实自适应执行器。

背景（方法学欠账）：E1 的"真实成功率"用贪心 follow_path 测，而系统最终用
AdaptiveExecutor 执行——若预测校准/排序只在旧执行器上成立，结论就有缝隙。
本实验把 ground truth 换成真实执行器：

  对每个候选：pred = wm.roll_out 预测成功率；true = AdaptiveExecutor N 种子 MC。
  报告：MAE、Spearman、pairwise 排序正确率、选中候选(按 score)真实成功率
  vs oracle(按 exec-true)差距；并按 pred 分箱看系统性偏差。

运行: python -m adaptive_grasp.experiments.e4_consistency [--mc 15]
"""
import argparse
import json
import os

import numpy as np

from ..envs.grasp2d import Grasp2DEnv
from ..envs.layouts import novel_layouts, train_layouts
from ..exec.executor import AdaptiveExecutor
from ..models.world_model import WorldModelEnsemble, collect_transitions
from ..planning.candidates import generate_candidates
from ..planning.selector import score_candidates
from .run_all import RESULTS, pairwise_rank_acc, spearman


def true_rate(wm, task, wp, n, seed0):
    return sum(AdaptiveExecutor(wm).execute(Grasp2DEnv(task, seed=seed0 + i), wp)["success"]
               for i in range(n)) / n


def run(mc=15):
    train_tasks = train_layouts(n=5, seed=11)
    tasks = novel_layouts(n=6, seed=77, familiar=True)
    trans = []
    for i, task in enumerate(train_tasks):
        trans += collect_transitions(Grasp2DEnv(task, seed=i), n_episodes=15,
                                     horizon=180, seed=i)
    wm = WorldModelEnsemble(n_members=4, seed=0)
    wm.train(trans, epochs=250)
    print(f"[wm] transitions={len(trans)}")

    preds, trues, rows = [], [], []
    pairs = []
    for ti, task in enumerate(tasks):
        cands = generate_candidates(task, seed=2)
        s0 = np.array([*task.start, *task.obj, 0.0])
        ranked = score_candidates(wm, task, cands, s0)
        tr = [true_rate(wm, task, r["waypoints"], mc, 9000 + 31 * ti + 7 * ri)
              for ri, r in enumerate(ranked)]
        preds += [r["pred_success"] for r in ranked]
        trues += tr
        pairs += [[round(float(r["pred_success"]), 4), round(t, 4)]
                  for r, t in zip(ranked, tr)]
        rows.append({"task": ti, "selected_true": round(tr[0], 3),
                     "oracle_true": round(max(tr), 3),
                     "pairwise": pairwise_rank_acc(
                         [r["pred_success"] for r in ranked], tr)})
        print(f"  task {ti}: selected={tr[0]:.2f} oracle={max(tr):.2f} "
              f"pairwise={rows[-1]['pairwise']}")

    preds, trues = np.array(preds), np.array(trues)
    from .run_all import PlattCalibrator
    plat = PlattCalibrator().fit(preds, trues)
    mae_cal = float(np.abs(np.array([plat(p) for p in preds]) - trues).mean())
    bins = [(0, .05), (.05, .15), (.15, .3), (.3, 1.01)]
    bin_stats = [{"pred_range": f"[{a},{b})", "n": int(((preds >= a) & (preds < b)).sum()),
                  "mean_pred": round(float(preds[(preds >= a) & (preds < b)].mean()), 3)
                  if ((preds >= a) & (preds < b)).any() else None,
                  "mean_true": round(float(trues[(preds >= a) & (preds < b)].mean()), 3)
                  if ((preds >= a) & (preds < b)).any() else None}
                 for a, b in bins]
    out = {"protocol": f"AdaptiveExecutor MC n={mc}/candidate, novel_familiar 6 tasks",
           "mae": round(float(np.abs(preds - trues).mean()), 3),
           "mae_platt_exec_fit": round(mae_cal, 3),
           "platt_a_b": [round(plat.a, 3), round(plat.b, 3)],
           "spearman": round(spearman(preds, trues), 3),
           "mean_pairwise": round(float(np.mean([r["pairwise"] for r in rows
                                                 if r["pairwise"] is not None])), 3),
           "selected_vs_oracle": [round(float(np.mean([r["selected_true"] for r in rows])), 3),
                                  round(float(np.mean([r["oracle_true"] for r in rows])), 3)],
           "calibration_bins": bin_stats, "pred_true_pairs": pairs, "rows": rows}
    print(f"\n=== E4 一致性 ===\n  MAE={out['mae']} (执行器口径Platt重校准后 {mae_cal:.3f}, "
          f"a={plat.a:.2f} b={plat.b:.2f})  Spearman={out['spearman']}  "
          f"pairwise={out['mean_pairwise']}")
    print(f"  选中候选真实均值={out['selected_vs_oracle'][0]} vs oracle={out['selected_vs_oracle'][1]}")
    for b in bin_stats:
        print(f"  pred∈{b['pred_range']:<11} n={b['n']:<3} "
              f"mean_pred={b['mean_pred']} mean_true={b['mean_true']}")
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "metrics_e4.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False
        fig, ax = plt.subplots(figsize=(4.2, 4))
        ax.scatter(preds, trues, s=26, alpha=0.8, edgecolor="k", lw=0.4)
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_xlabel("WM 预测成功率 (roll_out)")
        ax.set_ylabel(f"真实成功率 (AdaptiveExecutor MC n={mc})")
        ax.set_title("E4 想象推演 vs 真实执行一致性", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(RESULTS, "fig_e4_consistency.png"), dpi=140)
    except Exception as e:  # 图失败不影响指标产出
        print(f"[fig skipped] {e}")
    print("[done] results/metrics_e4.json")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=15, help="每候选真实执行种子数")
    run(mc=ap.parse_args().mc)
