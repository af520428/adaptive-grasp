# -*- coding: utf-8 -*-
"""归因 trace：E3 里 frozen_graph(0.27) 为何远低于 scratch(0.83)。

对每个 novel_familiar 测试任务打印：
  1) graph.query 是否出候选、候选 blocked 段数（修复后仍被挡=候选质量差）
  2) agent.plan 的 ranked 全列表（graph 候选是否被选择器排走=排序问题）
  3) 各模式选中候选 5 种子真实执行的成功率与失败原因分布
运行: python trace_e3_graph.py
"""
import numpy as np

from adaptive_grasp.agent import GraspAgent
from adaptive_grasp.envs.grasp2d import Grasp2DEnv
from adaptive_grasp.envs.layouts import novel_layouts, train_layouts
from adaptive_grasp.exec.executor import AdaptiveExecutor
from adaptive_grasp.models.world_model import WorldModelEnsemble, collect_transitions
from adaptive_grasp.planning.candidates import (generate_candidates, repair_waypoints,
                                                _seg_blocked)
from adaptive_grasp.planning.selector import score_candidates
from adaptive_grasp.experiments.run_all import e3_transfer


def n_blocked(task, wp):
    return sum(_seg_blocked(task, wp[i], wp[i + 1]) is not None
               for i in range(len(wp) - 1))


def mc(task, wp, seeds=(700, 713, 726, 739, 752)):
    ok, reasons = 0, []
    for sd in seeds:
        r = AdaptiveExecutor(wm).execute(Grasp2DEnv(task, seed=sd), wp)
        ok += int(r["success"])
        if not r["success"]:
            reasons.append(r["info"].get("fail_reason"))
    return ok, len(seeds), reasons


def main():
    train_tasks = train_layouts(n=5, seed=11)
    novel_fam = novel_layouts(n=6, seed=77, familiar=True)

    trans = []
    for i, task in enumerate(train_tasks):
        trans += collect_transitions(Grasp2DEnv(task, seed=i), n_episodes=15,
                                     horizon=180, seed=i)
    global wm
    wm = WorldModelEnsemble(n_members=4, seed=0)
    wm.train(trans, epochs=250)
    print("[wm trained]")

    out3 = e3_transfer(wm, train_tasks, novel_fam, novel_fam, n_seeds=5)
    for k in ("novel_familiar/scratch", "novel_familiar/fixed_bank",
              "novel_familiar/frozen_graph", "novel_familiar/evolve_graph"):
        v = out3["modes"][k]
        print(f"  {k:<28} succ={v['succ']:.2f} ci95={v['ci95']}")

    learner = GraspAgent(wm, mode="scratch", seed=7)
    bank = []
    for task in train_tasks:
        cands = generate_candidates(task, seed=3)
        s0 = np.array([*task.start, *task.obj, 0.0])
        from adaptive_grasp.planning.selector import select_best
        best, _ = select_best(wm, task, cands, s0)
        res = AdaptiveExecutor(wm).execute(Grasp2DEnv(task, seed=51), best["waypoints"],
                                           best["seg_risk"])
        from adaptive_grasp.planning.candidates import douglas_peucker
        wp_exec = douglas_peucker(res["traj"][::max(1, len(res["traj"]) // 12), :2][:14],
                                  eps=0.05)
        learner.learn_episode(task, wp_exec, res["success"], float(res["steps"]))
        bank.append((task, wp_exec))
    graph = learner.graph
    print(f"\n[train graph] {graph.stats()}  train成功写入bank={len(bank)}")

    frozen = GraspAgent(wm, mode="frozen_graph", graph=graph, bank=bank, seed=7)
    scratch = GraspAgent(wm, mode="scratch", seed=7)

    agg = {"graph": [0, 0], "graph_rewrite": [0, 0], "scratch": [0, 0]}
    fail_reasons = {}
    for ti, task in enumerate(novel_fam):
        s0 = np.array([*task.start, *task.obj, 0.0])
        qc = graph.query(task)
        print(f"\n== task {ti} ==")
        for c in qc:
            print(f"  graph候选 {c.name[:70]:<72} blk={n_blocked(task, c.waypoints)} "
                  f"wp={len(c.waypoints)}")
        ranked = score_candidates(wm, task, qc, s0) if qc else []
        for r in ranked[:3]:
            print(f"    pred={r['pred_success']:.3f} score={r['score']:.3f}")
        sc = generate_candidates(task, n_variants=4, seed=7)
        rs = score_candidates(wm, task, sc, s0)
        print(f"  scratch最优 {rs[0]['name']:<28} pred={rs[0]['pred_success']:.3f} "
              f"blk={n_blocked(task, rs[0]['waypoints'])}")
        fb, _ = frozen.plan(task)
        print(f"  frozen选中: {fb['name'][:70]}  pred={fb['pred_success']:.3f}")

        key = "graph" if fb["name"].startswith("graph:") else \
              "graph_rewrite" if fb["name"].startswith("graph_rewrite") else "scratch"
        ok, n, reasons = mc(task, fb["waypoints"])
        agg[key][0] += ok; agg[key][1] += n
        for rr in reasons:
            fail_reasons[rr] = fail_reasons.get(rr, 0) + 1
        ok_s, n_s, reasons_s = mc(task, rs[0]["waypoints"])
        for rr in reasons_s:
            fail_reasons["scratch:" + str(rr)] = fail_reasons.get("scratch:" + str(rr), 0) + 1
        print(f"  真实执行5种子: frozen选中({fb['name'][:22]})={ok}/{n}  "
              f"scratch最优={ok_s}/{n_s}")
        if qc:
            ok_g, n_g, rg = mc(task, qc[0].waypoints)
            print(f"                  graph.query[0]={ok_g}/{n_g} 原因={rg}")

    print("\n== 汇总: frozen实际选中候选类别 5种子成功率 ==")
    for k, (a, b) in agg.items():
        print(f"  {k:<14} {a}/{b}" + (f" = {a/b:.2f}" if b else ""))
    print("失败原因分布:", fail_reasons)


if __name__ == "__main__":
    main()
