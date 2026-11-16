# -*- coding: utf-8 -*-
"""融合①验证：SCOUT 式 belief 测试期适应（权重冻结，FiLM belief 在线更新）。

触发条件：计划期检测到 WM 预测坍缩（max pred < COLLAPSE_EPS）。
适应数据：同任务探针环境的真实转移（不污染评估 env 的步数预算）。
对照：results/trace_unfamiliar_baseline.txt（frozen 8/30, scratch 24/30）。

运行: PYTHONPATH=. python run_belief.py
输出: results/metrics_belief.json
"""
import copy
import json
import os
import time

import numpy as np

from adaptive_grasp.agent import GraspAgent
from adaptive_grasp.envs.grasp2d import Grasp2DEnv
from adaptive_grasp.envs.layouts import novel_layouts, train_layouts
from adaptive_grasp.exec.executor import AdaptiveExecutor
from adaptive_grasp.experiments.run_all import rate
from adaptive_grasp.models.world_model import WorldModelEnsemble, collect_transitions
from adaptive_grasp.planning.candidates import douglas_peucker, generate_candidates
from adaptive_grasp.planning.selector import select_best

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
BELIEF_DIM = 32


def build_learner(wm, train_tasks):
    learner = GraspAgent(wm, mode="scratch", seed=7)
    bank = []
    for task in train_tasks:
        cands = generate_candidates(task, seed=3)
        s0 = np.array([*task.start, *task.obj, 0.0])
        best, _ = select_best(wm, task, cands, s0)
        res = AdaptiveExecutor(wm).execute(Grasp2DEnv(task, seed=51),
                                           best["waypoints"], best["seg_risk"])
        wp_exec = douglas_peucker(res["traj"][::max(1, len(res["traj"]) // 12), :2][:14],
                                  eps=0.05)
        learner.learn_episode(task, wp_exec, res["success"], float(res["steps"]))
        bank.append((task, wp_exec))
    return learner, bank


def eval_cell(wm, graph, bank, mode, tasks, n_seeds=5, seed0=500):
    agent = GraspAgent(wm, mode=mode, graph=copy.deepcopy(graph), bank=bank,
                       seed=7, belief_adapt=True)
    ok, n, steps, n_adapt = 0, 0, 0, 0
    adapt_log = []
    for ti, task in enumerate(tasks):
        for ep in range(n_seeds):
            seed = seed0 + 13 * ep + ti
            agent.seed = seed
            res = agent.act(Grasp2DEnv(task, seed=seed))
            ok += int(res["success"]); n += 1; steps += res["steps"]
            if res["belief_adapted"]:
                n_adapt += 1
                l0, l1 = agent.belief_info
                adapt_log.append({"task": ti, "ep": ep,
                                  "loss_before": round(l0, 4),
                                  "loss_after": round(l1, 4),
                                  "pred_after": round(res["pred_success"], 3)})
    entry = rate(ok, n)
    entry["mean_steps"] = round(steps / max(n, 1), 1)
    entry["n_adaptations"] = n_adapt
    entry["adapt_log"] = adapt_log
    return entry


def main():
    t0 = time.time()
    train_tasks = train_layouts(n=5, seed=11)
    novel_fam = novel_layouts(n=6, seed=77, familiar=True)
    novel_unf = novel_layouts(n=6, seed=88, familiar=False)

    trans = []
    for i, task in enumerate(train_tasks):
        trans += collect_transitions(Grasp2DEnv(task, seed=i), n_episodes=15,
                                     horizon=180, seed=i)
    wm = WorldModelEnsemble(n_members=4, seed=0, belief_dim=BELIEF_DIM)
    wm.train(trans, epochs=250)
    print(f"[wm trained belief_dim={BELIEF_DIM}] transitions={len(trans)} "
          f"{time.time()-t0:.0f}s", flush=True)

    learner, bank = build_learner(wm, train_tasks)
    print(f"[learner] graph={learner.graph.stats()} bank={len(bank)} "
          f"{time.time()-t0:.0f}s", flush=True)

    report = {"belief_dim": BELIEF_DIM, "cells": {}}
    for set_name, tasks in (("novel_unfamiliar", novel_unf),
                            ("novel_familiar", novel_fam)):
        for mode in ("frozen_graph", "evolve_graph", "scratch"):
            entry = eval_cell(wm, learner.graph, bank, mode, tasks)
            report["cells"][f"{set_name}/{mode}"] = entry
            print(f"  {set_name}/{mode:<13} succ={entry['succ']:.2f} "
                  f"ci95={entry['ci95']} steps={entry['mean_steps']} "
                  f"adapt={entry['n_adaptations']}  {time.time()-t0:.0f}s", flush=True)
    report["meta"] = {"wall_time_s": round(time.time() - t0, 1),
                      "protocol": "5 seeds x 6 tasks, seed0=500, collapse-triggered "
                                  "path-probe TTT (2 feasible paths, 200 Adam steps lr=1e-2)",
                      "baseline": "trace_unfamiliar_baseline.txt: frozen 8/30, scratch 24/30"}
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "metrics_belief.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=float)
    print(f"[done] -> results/metrics_belief.json ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()