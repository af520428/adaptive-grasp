# -*- coding: utf-8 -*-
"""融合②验证：Beta 后验 + VOI 主动试探的序贯任务流演化增益。

主张：evolve_graph 在任务流中主动消解不确定边（VOI 匹配试探）并把失败也沉淀为
选择压力，因此随流推进表现上升、图真正增长；frozen_graph 原地踏步。

协议：12 个新颖任务 × 3 种子，序贯呈现；前 6 vs 后 6 成功率 + Wilson95 + 图统计。
  默认流：熟悉/陌生交替（几何规划器强，演化边际小——对照用）；
  --wall：密封墙流（scratch=0 的 regime，图是唯一可行结构来源，演化的主场）。
运行: PYTHONPATH=. python run_evolve.py [--wall]
输出: results/metrics_evolve.json / results/metrics_evolve_wall.json
"""
import argparse
import copy
import json
import os
import time

import numpy as np

from adaptive_grasp.agent import GraspAgent
from adaptive_grasp.envs.grasp2d import Grasp2DEnv
from adaptive_grasp.envs.hard_layouts import wall_test_layouts, wall_train_layouts
from adaptive_grasp.envs.layouts import novel_layouts, train_layouts
from adaptive_grasp.exec.executor import AdaptiveExecutor
from adaptive_grasp.experiments.run_all import rate
from adaptive_grasp.models.world_model import WorldModelEnsemble, collect_transitions
from adaptive_grasp.planning.candidates import douglas_peucker, generate_candidates
from adaptive_grasp.planning.selector import select_best

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def main(wall=False):
    t0 = time.time()
    if wall:
        train_tasks = wall_train_layouts(6, 21)
        stream = wall_test_layouts(12, 33)
    else:
        train_tasks = train_layouts(n=5, seed=11)
        fam = novel_layouts(n=6, seed=77, familiar=True)
        unf = novel_layouts(n=6, seed=88, familiar=False)
        stream = [t for pair in zip(fam, unf) for t in pair]   # 熟悉/陌生交替

    trans = []
    for i, task in enumerate(train_tasks):
        trans += collect_transitions(Grasp2DEnv(task, seed=i), n_episodes=15,
                                     horizon=180, seed=i)
    wm = WorldModelEnsemble(n_members=4, seed=0, belief_dim=32)
    wm.train(trans, epochs=250)
    print(f"[wm trained] {time.time()-t0:.0f}s", flush=True)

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
    stats0 = learner.graph.stats()
    print(f"[learner] graph={stats0} {time.time()-t0:.0f}s", flush=True)

    report = {"train_graph_stats": stats0, "modes": {}}
    for mode in ("frozen_graph", "evolve_graph"):
        agent = GraspAgent(wm, mode=mode, graph=copy.deepcopy(learner.graph),
                           bank=bank, seed=7, belief_adapt=True)
        per_task, steps_tot = [], 0
        for ti, task in enumerate(stream):
            ok = 0
            for ep in range(3):
                seed = 500 + 13 * ep + ti
                agent.seed = seed
                res = agent.act(Grasp2DEnv(task, seed=seed))
                ok += int(res["success"])
                steps_tot += res["steps"]
            per_task.append(ok / 3)
            label = "wall" if wall else ("fam" if ti % 2 == 0 else "unf")
            print(f"  {mode} task{ti:2d} ({label}): "
                  f"{ok}/3  {time.time()-t0:.0f}s", flush=True)
        h1 = int(round(sum(per_task[:6]) * 3))
        h2 = int(round(sum(per_task[6:]) * 3))
        report["modes"][mode] = {
            "per_task_succ": per_task,
            "first_half": rate(h1, 18), "second_half": rate(h2, 18),
            "overall": rate(h1 + h2, 36),
            "final_graph_stats": agent.graph.stats(),
            "n_probes": agent.n_probes,
            "mean_steps": round(steps_tot / 36, 1),
        }
        m = report["modes"][mode]
        print(f"  [{mode}] first={m['first_half']['succ']:.2f} "
              f"second={m['second_half']['succ']:.2f} steps={m['mean_steps']} "
              f"probes={m['n_probes']} graph={m['final_graph_stats']}", flush=True)
    report["meta"] = {"wall_time_s": round(time.time() - t0, 1), "wall": wall,
                      "protocol": "12 sequential novel tasks x 3 seeds; "
                                  "both modes share belief TTT, only evolution differs"}
    os.makedirs(RESULTS, exist_ok=True)
    fname = "metrics_evolve_wall.json" if wall else "metrics_evolve.json"
    with open(os.path.join(RESULTS, fname), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=float)
    print(f"[done] -> results/{fname} ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wall", action="store_true")
    main(wall=ap.parse_args().wall)