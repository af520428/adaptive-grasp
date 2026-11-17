# -*- coding: utf-8 -*-
"""实验 runner（2D 快速层）—— 加固版。

评估方法学（对齐国际惯例）：
  · 每候选/每策略 25 次 MC rollout（AWE/RLBench 协议量级）
  · 成功率报 Wilson 95% 置信区间
  · 世界模型预测经 Platt 缩放校准（留出校准任务集拟合，不接触测试任务），
    同时报排序质量（pairwise 正确率）——排序与概率分开评估
  · fixed_bank 基线装备对齐：模板同样过几何修复通道（仍不允许结构改写）
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import numpy as np

from ..envs.grasp2d import Grasp2DEnv
from ..envs.layouts import novel_layouts, train_layouts
from ..agent import GraspAgent, retarget_template
from ..exec.executor import AdaptiveExecutor
from ..models.world_model import WorldModelEnsemble, collect_transitions
from ..planning.candidates import (Candidate, douglas_peucker, generate_candidates,
                                   repair_waypoints)
from ..planning.selector import select_best, score_candidates

RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "results")


# ---------------------------------------------------------------- 统计工具
def wilson(p: float, n: int, z=1.96):
    if n == 0:
        return 0.0, 0.0
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def rate(n_succ: int, n: int):
    lo, hi = wilson(n_succ / max(n, 1), n)
    return {"succ": n_succ / max(n, 1), "n": n, "ci95": [round(lo, 3), round(hi, 3)]}


def pairwise_rank_acc(preds, trues):
    ok = tot = 0
    for i in range(len(preds)):
        for j in range(i + 1, len(preds)):
            dp = preds[i] - preds[j]
            dt = trues[i] - trues[j]
            if abs(dt) < 1e-9 or abs(dp) < 1e-9:
                continue
            tot += 1
            ok += int(np.sign(dp) == np.sign(dt))
    return ok / tot if tot else None


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    ra = (ra - ra.mean()) / (np.std(ra) + 1e-9)
    rb = (rb - rb.mean()) / (np.std(rb) + 1e-9)
    return float(np.mean(ra * rb))


class PlattCalibrator:
    """1D Platt 缩放：p_cal = sigmoid(a*logit(p_raw)+b)，留出任务集拟合。"""

    def __init__(self):
        self.a, self.b = 1.0, 0.0

    @staticmethod
    def _logit(p):
        p = np.clip(p, 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p))

    def fit(self, preds, outcomes, iters=400, lr=0.1):
        x = self._logit(np.asarray(preds, float))
        y = np.asarray(outcomes, float)
        for _ in range(iters):
            z = self.a * x + self.b
            e = 1 / (1 + np.exp(-z)) - y
            self.a -= lr * float(np.mean(e * x))
            self.b -= lr * float(np.mean(e))
        return self

    def __call__(self, p):
        return float(1 / (1 + np.exp(-(self.a * self._logit(p) + self.b))))


# ---------------------------------------------------------------- 通用
def follow_path(env: Grasp2DEnv, wp, max_steps=500):
    env.reset()
    s = env.state()
    wp = [np.asarray(w, float) for w in wp]
    steps, res = 0, None
    while steps < max_steps:
        if len(wp) > 1 and np.linalg.norm(s[:2] - wp[1]) < 0.025:
            wp = wp[1:]
            continue
        tgt = wp[1] if len(wp) > 1 else wp[-1]
        d = np.asarray(tgt) - s[:2]
        n = np.linalg.norm(d)
        a = d / max(n, 1e-9) * min(n, env.MAX_STEP)
        res = env.step(a)
        s = res.obs
        steps += 1
        if res.done:
            break
    return res


def true_success(task, wp, n, seed0):
    ok = sum(follow_path(Grasp2DEnv(task, seed=seed0 + i), wp).success for i in range(n))
    return ok, n


# ---------------------------------------------------------------- E1
def e1_selection(wm, calib_tasks, eval_tasks, mc=25, seed0=3100):
    """留出校准任务拟合 Platt；测试任务上评估校准 MAE 与排序质量。"""
    cal_p, cal_y = [], []
    for ti, task in enumerate(calib_tasks):
        cands = generate_candidates(task, seed=1)
        s0 = np.array([*task.start, *task.obj, 0.0])
        for r in score_candidates(wm, task, cands, s0):
            k, n = true_success(task, r["waypoints"], max(mc // 2, 5), seed0 + 31 * ti)
            cal_p.append(r["pred_success"]); cal_y.append(k / n)
    plat = PlattCalibrator().fit(cal_p, cal_y)

    rows, errs, raw_errs, top, oracle_n = [], [], [], 0, 0
    for ti, task in enumerate(eval_tasks):
        cands = generate_candidates(task, seed=1)
        s0 = np.array([*task.start, *task.obj, 0.0])
        best, ranked = select_best(wm, task, cands, s0)
        trues, ns = [], []
        for ri, r in enumerate(ranked):
            k, n = true_success(task, r["waypoints"], mc, seed0 + 97 * ti + 7 * ri)
            trues.append(k / n); ns.append(n)
        top += ns[0] and int(round(trues[0] * ns[0]))
        oracle_n += max(int(round(trues[i] * ns[i])) for i in range(len(trues)))
        for r, t in zip(ranked, trues):
            errs.append(abs(t - plat(r["pred_success"])))
            raw_errs.append(abs(t - r["pred_success"]))
        rows.append({
            "task": ti, "selected": ranked[0]["name"],
            "pred_raw": round(ranked[0]["pred_success"], 3),
            "pred_cal": round(plat(ranked[0]["pred_success"]), 3),
            "true": round(trues[0], 3),
            "true_ci95": [round(x, 3) for x in wilson(trues[0], ns[0])],
            "oracle": round(max(trues), 3),
            "pairwise_acc": pairwise_rank_acc([r["pred_success"] for r in ranked], trues),
        })
    all_pair = [r["pairwise_acc"] for r in rows if r["pairwise_acc"] is not None]
    n_tot = sum(len(generate_candidates(t, seed=1)) for t in eval_tasks)  # 近似总量
    return {
        "rows": rows,
        "platt": {"a": round(plat.a, 3), "b": round(plat.b, 3)},
        "calibration_mae_raw": float(np.mean(raw_errs)),
        "calibration_mae_calibrated": float(np.mean(errs)),
        "mean_pairwise_rank_acc": float(np.mean(all_pair)) if all_pair else None,
        "_top_succ": top, "_oracle_succ": oracle_n,
    }


# ---------------------------------------------------------------- E2
def e2_adaptive(wm, tasks, n_seeds=5, seed0=41):
    out = {k: {"ok": 0, "n": 0, "wp": 0.0, "steps": 0.0, "ins": 0.0, "pru": 0.0,
               "rep": 0.0} for k in ("adaptive", "fixed_sparse", "fixed_dense")}
    for ti, task in enumerate(tasks):
        cands = generate_candidates(task, seed=2)
        s0 = np.array([*task.start, *task.obj, 0.0])
        best, _ = select_best(wm, task, cands, s0)
        wp = best["waypoints"]
        dense = []
        for w0, w1 in zip(wp[:-1], wp[1:]):
            w0, w1 = np.asarray(w0), np.asarray(w1)
            dense += [w0 + (w1 - w0) / 3, w0 + 2 * (w1 - w0) / 3]
        dense.append(np.asarray(wp[-1]))
        for ep in range(n_seeds):
            seed = seed0 + 13 * ep + ti
            res_a = AdaptiveExecutor(wm).execute(
                Grasp2DEnv(task, seed=seed), wp, list(best["seg_risk"]))
            ex_f = AdaptiveExecutor(wm, risk_high=9, dev_thresh=9,
                                    allow_prune=False, allow_replan=False)
            res_s = ex_f.execute(Grasp2DEnv(task, seed=seed), wp, [0] * len(wp))
            res_d = ex_f.execute(Grasp2DEnv(task, seed=seed), np.array(dense),
                                 [0] * len(dense))
            for k, res, nwp in (("adaptive", res_a, len(wp) + res_a["inserted"] - res_a["pruned"]),
                                ("fixed_sparse", res_s, len(wp)),
                                ("fixed_dense", res_d, len(dense))):
                o = out[k]
                o["ok"] += int(res["success"]); o["n"] += 1
                o["wp"] += nwp; o["steps"] += res["steps"]
                o["ins"] += res.get("inserted", 0); o["pru"] += res.get("pruned", 0)
                o["rep"] += res.get("replans", 0)
    for k in out:
        n = max(out[k]["n"], 1)
        out[k].update(rate(out[k]["ok"], n))
        for f in ("wp", "steps", "ins", "pru", "rep"):
            out[k][f] = round(out[k][f] / n, 2)
    return out


# ---------------------------------------------------------------- E3
def _fair_bank_candidates(bank, task):
    """装备对齐的固定库：模板过同样的修复通道，但仍只做相似变换重定向（无结构改写）。"""
    cands = []
    for (old, tpl) in bank:
        wp = retarget_template(tpl, old, task)
        wp = repair_waypoints(task, repair_waypoints(task, wp))
        wp = douglas_peucker(wp, eps=task.max_step * 0.625) if len(wp) > 2 else wp
        cands.append(Candidate(wp, f"bank:{id(old) % 1000}", {}))
    return cands


def e3_transfer(wm, train_tasks, novel_fam, novel_unfam, n_seeds=5, seed0=500,
                env_factory=None, dev_thresh=None):
    mk_env = env_factory or (lambda t, sd: Grasp2DEnv(t, seed=sd))
    ex_kw = {} if dev_thresh is None else {"dev_thresh": dev_thresh}
    dp_eps = train_tasks[0].max_step * 0.625   # 2D: 0.08*0.625=0.05（与原字面量一致）
    learner = GraspAgent(wm, mode="scratch", seed=7,
                         executor=AdaptiveExecutor(wm, **ex_kw), env_factory=env_factory)
    bank = []
    for task in train_tasks:
        cands = generate_candidates(task, seed=3)
        s0 = np.array([*task.start, *task.obj, 0.0])
        best, _ = select_best(wm, task, cands, s0)
        res = AdaptiveExecutor(wm, **ex_kw).execute(mk_env(task, 51), best["waypoints"],
                                                    best["seg_risk"])
        wp_exec = douglas_peucker(res["traj"][::max(1, len(res["traj"]) // 12), :2][:14],
                                  eps=dp_eps)
        learner.learn_episode(task, wp_exec, res["success"], float(res["steps"]))
        bank.append((task, wp_exec))
    stats0 = {"graph": learner.graph.stats(), "bank": len(bank)}

    agents = {
        "scratch": GraspAgent(wm, mode="scratch", seed=7,
                              executor=AdaptiveExecutor(wm, **ex_kw), env_factory=env_factory),
        "fixed_bank": None,
        "frozen_graph": GraspAgent(wm, mode="frozen_graph", graph=learner.graph,
                                   bank=bank, seed=7,
                                   executor=AdaptiveExecutor(wm, **ex_kw), env_factory=env_factory),
        "evolve_graph": GraspAgent(wm, mode="evolve_graph", graph=learner.graph,
                                   bank=bank, seed=7,
                                   executor=AdaptiveExecutor(wm, **ex_kw), env_factory=env_factory),
    }
    import copy
    out = {"train_graph_stats": stats0, "modes": {}}
    for set_name, tasks in (("novel_familiar", novel_fam), ("novel_unfamiliar", novel_unfam)):
        for mode in ("scratch", "fixed_bank", "frozen_graph", "evolve_graph"):
            agent = agents[mode]
            if mode == "evolve_graph":
                agent.graph = copy.deepcopy(learner.graph)
            ok, n, steps = 0, 0, 0
            for ti, task in enumerate(tasks):
                for ep in range(n_seeds):
                    seed = seed0 + 13 * ep + ti
                    env = mk_env(task, seed)
                    if mode == "fixed_bank":
                        s0 = np.array([*task.start, *task.obj, 0.0])
                        cands = _fair_bank_candidates(bank, task)
                        cands += generate_candidates(task, n_variants=1, seed=seed)
                        best, _ = select_best(wm, task, cands, s0)
                        res = AdaptiveExecutor(wm, **ex_kw).execute(env, best["waypoints"],
                                                                    best["seg_risk"])
                    else:
                        agent.seed = seed
                        res = agent.act(env)
                    ok += int(res["success"]); n += 1; steps += res["steps"]
            entry = rate(ok, n)
            entry["mean_steps"] = round(steps / max(n, 1), 1)
            out["modes"][f"{set_name}/{mode}"] = entry
    out["final_graph_stats"] = learner.graph.stats()
    return out


# ---------------------------------------------------------------- 主流程
def run(quick=False):
    os.makedirs(RESULTS, exist_ok=True)
    t0 = time.time()
    n_train, n_test = (3, 3) if quick else (5, 6)
    mc = 8 if quick else 25
    n_seeds = 2 if quick else 5
    train_tasks = train_layouts(n=n_train, seed=11)
    calib_tasks = novel_layouts(n=3, seed=55, familiar=True)   # 留出校准集（不进测试）
    novel_fam = novel_layouts(n=n_test, seed=77, familiar=True)
    novel_unf = novel_layouts(n=n_test, seed=88, familiar=False)

    trans = []
    for i, task in enumerate(train_tasks):
        trans += collect_transitions(Grasp2DEnv(task, seed=i),
                                     n_episodes=10 if quick else 15,
                                     horizon=180, seed=i)
    wm = WorldModelEnsemble(n_members=4, seed=0)
    wm.train(trans, epochs=120 if quick else 250)
    print(f"[wm] transitions={len(trans)}  {time.time()-t0:.0f}s")

    report = {}
    print("[E1] selection quality (Platt-calibrated) ...")
    report["E1_selection"] = e1_selection(wm, calib_tasks, train_tasks + novel_fam, mc=mc)
    e1 = report["E1_selection"]
    print(f"    raw MAE={e1['calibration_mae_raw']:.3f} -> calibrated MAE="
          f"{e1['calibration_mae_calibrated']:.3f}  pairwise={e1['mean_pairwise_rank_acc']}")
    print("[E2] adaptive insertion ...")
    report["E2_adaptive"] = e2_adaptive(wm, novel_fam[:n_test], n_seeds=n_seeds)
    for k in ("adaptive", "fixed_sparse", "fixed_dense"):
        v = report["E2_adaptive"][k]
        print(f"    {k:<14} succ={v['succ']:.2f} ci95={v['ci95']}")
    print("[E3] transfer & evolution ...")
    report["E3_transfer"] = e3_transfer(wm, train_tasks, novel_fam, novel_unf,
                                        n_seeds=n_seeds)
    for k, v in report["E3_transfer"]["modes"].items():
        print(f"    {k:<28} succ={v['succ']:.2f} ci95={v['ci95']} steps={v['mean_steps']}")
    report["meta"] = {"wall_time_s": round(time.time() - t0, 1), "quick": quick,
                      "mc_per_candidate": mc, "seeds_per_cell": n_seeds,
                      "protocol": "25-rollout MC + Wilson95 + Platt calibration + fair bank"}

    with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=float)
    _figures(report)
    _markdown(report)
    print(f"[done] results -> {RESULTS}  ({time.time()-t0:.0f}s)")


def _figures(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    e1 = report["E1_selection"]["rows"]
    pred = [r["pred_cal"] for r in e1]
    true = [r["true"] for r in e1]
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.scatter(pred, true, s=30, alpha=0.8, edgecolor="k", lw=0.4)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("WM 预测成功率(Platt 校准后)")
    ax.set_ylabel("真实成功率(MC)")
    ax.set_title("E1 校准后的预测-真实对照", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig_e1_calibration.png"), dpi=140)

    e2 = report["E2_adaptive"]
    names = ["自适应插点", "固定稀疏", "固定稠密"]
    keys = ["adaptive", "fixed_sparse", "fixed_dense"]
    succ = [e2[k]["succ"] for k in keys]
    lo = [e2[k]["succ"] - e2[k]["ci95"][0] for k in keys]
    hi = [e2[k]["ci95"][1] - e2[k]["succ"] for k in keys]
    wp = [e2[k]["wp"] for k in keys]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.3))
    axs[0].bar(names, succ, yerr=[lo, hi], capsize=4, color=["#4c8", "#bbb", "#89c"])
    axs[0].set_ylabel("成功率"); axs[0].set_title("E2 成功率(95%CI)")
    axs[1].bar(names, wp, color=["#4c8", "#bbb", "#89c"])
    axs[1].set_ylabel("平均使用路标点数"); axs[1].set_title("E2 结构密度")
    for ax in axs:
        ax.tick_params(axis="x", labelsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig_e2_adaptive.png"), dpi=140)

    modes = ["scratch", "fixed_bank", "frozen_graph", "evolve_graph"]
    sets = ["novel_familiar", "novel_unfamiliar"]
    x = np.arange(len(modes)); wb = 0.38
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    for i, st in enumerate(sets):
        vals = [report["E3_transfer"]["modes"][f"{st}/{m}"]["succ"] for m in modes]
        los = [report["E3_transfer"]["modes"][f"{st}/{m}"]["succ"]
               - report["E3_transfer"]["modes"][f"{st}/{m}"]["ci95"][0] for m in modes]
        his = [report["E3_transfer"]["modes"][f"{st}/{m}"]["ci95"][1]
               - report["E3_transfer"]["modes"][f"{st}/{m}"]["succ"] for m in modes]
        ax.bar(x + (i - 0.5) * wb, vals, wb, yerr=[los, his], capsize=3,
               label="新起终点(熟悉障碍)" if i == 0 else "新起终点(陌生障碍)")
    ax.set_xticks(x); ax.set_xticklabels(modes, fontsize=9)
    ax.set_ylabel("成功率(95%CI)"); ax.set_ylim(0, 1.1)
    ax.set_title("E3 新颖起终点迁移（每格 n=30，Wilson95）", fontsize=11)
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(RESULTS, "fig_e3_transfer.png"), dpi=140)


def _markdown(report):
    e1, e2, e3 = report["E1_selection"], report["E2_adaptive"], report["E3_transfer"]
    lines = [
        "# 自适应抓取算法验证报告（2D 快速层 · 加固版）", "",
        f"- 协议：每候选 {report['meta']['mc_per_candidate']} 次 MC rollout，"
        f"每格 {report['meta']['seeds_per_cell']} 种子 × 6 任务；Wilson 95% CI",
        f"- 校准：Platt 缩放（留出 3 个校准任务拟合，a={e1['platt']['a']}, b={e1['platt']['b']}）",
        f"- E1 校准 MAE：原始 {e1['calibration_mae_raw']:.3f} → 校准后 "
        f"**{e1['calibration_mae_calibrated']:.3f}**；pairwise 排序正确率 "
        f"**{e1['mean_pairwise_rank_acc']:.2f}**",
        "", "## E2 执行期风险门控自适应插点", "",
        "| 策略 | 成功率 | 95%CI | 平均路标点 | 平均步数 |",
        "|---|---|---|---|---|",
    ]
    for k, n in (("adaptive", "自适应插点"), ("fixed_sparse", "固定稀疏"),
                 ("fixed_dense", "固定稠密")):
        v = e2[k]
        lines.append(f"| {n} | {v['succ']:.2f} | [{v['ci95'][0]:.2f}, {v['ci95'][1]:.2f}] "
                     f"| {v['wp']} | {v['steps']} |")
    lines += [
        f"- 自适应行为(每任务): 插点 {e2['adaptive']['ins']} / 剪枝 {e2['adaptive']['pru']} "
        f"/ 重规划 {e2['adaptive']['rep']}",
        "", "## E3 新颖起终点迁移（A→B 经验 → A–C 泛化）", "",
        "| 任务集 | scratch | fixed_bank(对齐) | frozen_graph | evolve_graph |",
        "|---|---|---|---|---|",
    ]
    for st in ("novel_familiar", "novel_unfamiliar"):
        cells = []
        for m in ("scratch", "fixed_bank", "frozen_graph", "evolve_graph"):
            v = e3["modes"][f"{st}/{m}"]
            cells.append(f"{v['succ']:.2f} [{v['ci95'][0]:.2f},{v['ci95'][1]:.2f}]")
        lines.append(f"| {st} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"- 技能图：学习期 {e3['train_graph_stats']} → 演化后 {e3['final_graph_stats']}",
        "> fixed_bank 与其他方法使用同一几何修复通道（装备对齐），唯一差异是结构不可改写。",
    ]
    with open(os.path.join(RESULTS, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    run(quick=ap.parse_args().quick)
