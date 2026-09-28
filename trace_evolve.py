# -*- coding: utf-8 -*-
"""对照 trace：evolve_graph 为何落后 frozen_graph（0.53 vs 0.83）。

同一批 novel_familiar 任务×种子分别跑 frozen 与 evolve，打印：
  1) 每次成败分歧的 episode：两边选中的候选名；
  2) evolve 每写回一次：图新增了什么边、哪些已有边的模式点被覆盖。
运行: python trace_evolve.py
"""
import copy

import numpy as np

from adaptive_grasp.agent import GraspAgent
from adaptive_grasp.envs.grasp2d import Grasp2DEnv
from adaptive_grasp.envs.layouts import novel_layouts, train_layouts
from adaptive_grasp.exec.executor import AdaptiveExecutor
from adaptive_grasp.models.world_model import WorldModelEnsemble, collect_transitions
from adaptive_grasp.planning.candidates import douglas_peucker, generate_candidates
from adaptive_grasp.planning.selector import select_best


def snap_edges(g):
    return {k: (e.n, round(e.succ_rate, 2), e.pattern.shape[0])
            for k, e in g.edges.items()}


def main():
    train_tasks = train_layouts(n=5, seed=11)
    novel_fam = novel_layouts(n=6, seed=77, familiar=True)
    trans = []
    for i, task in enumerate(train_tasks):
        trans += collect_transitions(Grasp2DEnv(task, seed=i), n_episodes=15,
                                     horizon=180, seed=i)
    wm = WorldModelEnsemble(n_members=4, seed=0)
    wm.train(trans, epochs=250)
    print("[wm trained]")

    learner = GraspAgent(wm, mode="scratch", seed=7)
    bank = []
    for task in train_tasks:
        cands = generate_candidates(task, seed=3)
        s0 = np.array([*task.start, *task.obj, 0.0])
        best, _ = select_best(wm, task, cands, s0)
        res = AdaptiveExecutor(wm).execute(Grasp2DEnv(task, seed=51), best["waypoints"],
                                           best["seg_risk"])
        wp_exec = douglas_peucker(res["traj"][::max(1, len(res["traj"]) // 12), :2][:14],
                                  eps=0.05)
        learner.learn_episode(task, wp_exec, res["success"], float(res["steps"]))
        bank.append((task, wp_exec))
    g0 = learner.graph
    print(f"[train graph] {g0.stats()}")

    fr = GraspAgent(wm, mode="frozen_graph", graph=copy.deepcopy(g0), bank=bank, seed=7)
    ev = GraspAgent(wm, mode="evolve_graph", graph=copy.deepcopy(g0), bank=bank, seed=7)

    diff = ok_f = ok_e = 0
    for ti, task in enumerate(novel_fam):
        for ep in range(5):
            seed = 500 + 13 * ep + ti
            snap_before = snap_edges(ev.graph)
            res_f = fr.act(Grasp2DEnv(task, seed=seed))
            res_e = ev.act(Grasp2DEnv(task, seed=seed))
            ok_f += int(res_f["success"]); ok_e += int(res_e["success"])
            after = snap_edges(ev.graph)
            if res_e["success"]:
                new_e = [k for k in after if k not in snap_before]
                bumped = [k for k in after if k in snap_before
                          and after[k][0] != snap_before[k][0]]
                if new_e or bumped:
                    print(f"  写回 t{ti}e{ep} chosen={res_e['chosen'][:44]:<46} "
                          f"新边={new_e} 计数+1={bumped}")
            if res_f["success"] != res_e["success"]:
                diff += 1
                changed = [k for k in after if k in snap_before
                           and after[k][2] != snap_before[k][2]]
                print(f"  分歧#{diff} t{ti}ep{ep}: frozen={res_f['success']} "
                      f"({res_f['chosen'][:40]}) | evolve={res_e['success']} "
                      f"({res_e['chosen'][:40]}) | 模式被覆盖={changed}")
    print(f"\n总计: frozen {ok_f}/30  evolve {ok_e}/30  分歧 {diff} 次")
    print(f"evolve 最终图: {snap_edges(ev.graph)}")


if __name__ == "__main__":
    main()
