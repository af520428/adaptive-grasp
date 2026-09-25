# -*- coding: utf-8 -*-
"""E3b 端到端 trace（HANDOFF「下一步」第 1 项）：一次分辨三候选原因。

  (a) fine 补丁候选不干净      → ranked 全列表逐条 blocked 段数
  (b) 排序没选中干净候选      → chosen vs 最干净候选 + 分数分解
  (c) 0.04 净空缺口物理不可过  → 真缺口 + 垂直引导 oracle 直接执行（纯跟随）

bank 构建与 e3_transfer 完全一致。运行: python trace_e3b.py
"""
import os
import pickle

import numpy as np

from adaptive_grasp.agent import GraspAgent
from adaptive_grasp.envs.grasp2d import Grasp2DEnv
from adaptive_grasp.envs.hard_layouts import wall_test_layouts, wall_train_layouts
from adaptive_grasp.exec.executor import AdaptiveExecutor
from adaptive_grasp.memory.skill_graph import SkillGraph
from adaptive_grasp.models.world_model import WorldModelEnsemble, collect_transitions
from adaptive_grasp.planning.candidates import (_seg_blocked, douglas_peucker,
                                                generate_candidates)
from adaptive_grasp.planning.selector import select_best

W_SUCCESS, W_COST, W_RISK = 1.0, 0.35, 0.5  # 与 selector.py 一致
WM_CACHE = os.path.join("results", "_wm_wall_6_21.pkl")


def blocked_ids(task, wp):
    wp = np.asarray(wp, float)
    return [i for i in range(len(wp) - 1)
            if _seg_blocked(task, wp[i], wp[i + 1]) is not None]


def exec_trials(wm, task, wp, n=10, seed0=900, adaptive=True):
    """同一候选换 n 个环境种子执行，返回 (成功数, 失败原因计数)。"""
    ok, reasons = 0, {}
    for i in range(n):
        env = Grasp2DEnv(task, seed=seed0 + i)
        if adaptive:
            res = AdaptiveExecutor(wm).execute(env, wp)
        else:  # 纯跟随：自适应分支全关，执行动力学与 WM 质量解耦
            res = AdaptiveExecutor(wm, risk_high=9, dev_thresh=9,
                                   allow_prune=False, allow_replan=False
                                   ).execute(env, wp)
        ok += int(res["success"])
        key = "success" if res["success"] else str(res["info"].get("fail_reason"))
        reasons[key] = reasons.get(key, 0) + 1
    return ok, reasons


def get_wm(train_tasks):
    if os.path.exists(WM_CACHE):
        with open(WM_CACHE, "rb") as f:
            return pickle.load(f)
    trans = []
    for i, task in enumerate(train_tasks):
        trans += collect_transitions(Grasp2DEnv(task, seed=i), n_episodes=15,
                                     horizon=180, seed=i)
    wm = WorldModelEnsemble(n_members=4, seed=0)
    wm.train(trans, epochs=250)
    os.makedirs("results", exist_ok=True)
    with open(WM_CACHE, "wb") as f:
        pickle.dump(wm, f)
    return wm


def main():
    train_tasks = wall_train_layouts(6, 21)
    test_tasks = wall_test_layouts(6, 33)
    wm = get_wm(train_tasks)
    print(f"[wm] loaded/cached -> {WM_CACHE}")

    # ---- 建 bank（与 e3_transfer 完全一致） ----
    learner = GraspAgent(wm, mode="scratch", seed=7)
    bank = []
    for ti, task in enumerate(train_tasks):
        cands = generate_candidates(task, seed=3)
        s0 = np.array([*task.start, *task.obj, 0.0])
        best, _ = select_best(wm, task, cands, s0)
        res = AdaptiveExecutor(wm).execute(Grasp2DEnv(task, seed=51),
                                           best["waypoints"], best["seg_risk"])
        wp_exec = douglas_peucker(
            res["traj"][::max(1, len(res["traj"]) // 12), :2][:14], eps=0.05)
        learner.learn_episode(task, wp_exec, res["success"], float(res["steps"]))
        bank.append((task, wp_exec))
        print(f"[bank {ti}] exec_success={res['success']} steps={res['steps']} "
              f"n_wp={len(wp_exec)}")

    # ---- plan(test[0])：ranked 全列表 + 分数分解 ----
    task = test_tasks[0]
    gap = SkillGraph._nearest_gap(task, np.asarray(task.obj))
    d_direct = float(np.linalg.norm(np.asarray(task.goal) - np.asarray(task.obj)))
    d_via = float(np.linalg.norm(gap - np.asarray(task.obj))
                  + np.linalg.norm(np.asarray(task.goal) - gap))
    print(f"\n[test0] start={tuple(round(v, 3) for v in task.start)} "
          f"obj={tuple(round(v, 3) for v in task.obj)} "
          f"goal={tuple(round(v, 3) for v in task.goal)} obs={len(task.obstacles)}")
    print(f"[test0] gap_center={np.round(gap, 3).tolist()}  "
          f"obj->goal direct={d_direct:.3f} via_gap={d_via:.3f}")

    agent = GraspAgent(wm, mode="evolve_graph", graph=learner.graph, bank=bank, seed=0)
    best, ranked = agent.plan(task)
    cmax = max(r["pred_cost"] for r in ranked) or 1.0

    print(f"\n=== ranked 全列表（n={len(ranked)}） score = 1.0*succ - "
          f"0.35*cost/cmax - 0.5*risk - 2.0*blk ===")
    for r in ranked:
        blk = blocked_ids(task, r["waypoints"])
        risk = float(np.mean(r["seg_risk"])) if len(r["seg_risk"]) else 0.0
        print(f"  {r['name']:<36} nwp={len(r['waypoints']):2d} blk={len(blk)}{blk} "
              f"succ={r['pred_success']:.3f} cost={r['pred_cost']:.2f} "
              f"risk={risk:.3f} | score={r['score']:.3f}")
    print(f"chosen = {best['name']}")
    print(f"chosen wp = {np.round(np.asarray(best['waypoints']), 3).tolist()}")

    # ---- 物理执行验证 ----
    clean = [r for r in ranked if not blocked_ids(task, r["waypoints"])]
    print(f"\n[总结] blk=0 候选数: {len(clean)}/{len(ranked)}")

    if clean:
        target = clean[0]
        print(f"\n--- (4a) 最干净候选直接执行: {target['name']} ---")
        ok, reasons = exec_trials(wm, task, target["waypoints"], n=10)
        print(f"    success {ok}/10  reasons={reasons}")
    print(f"\n--- (4b) chosen 直接执行: {best['name']} ---")
    ok, reasons = exec_trials(wm, task, best["waypoints"], n=10)
    print(f"    success {ok}/10  reasons={reasons}")

    print("\n--- (4c) oracle（start->obj->真缺口±0.25 垂直引导->goal，纯跟随） ---")
    axis = None
    d2 = sorted((np.linalg.norm(np.array(o[:2]) - gap), o) for o in task.obstacles)
    a, b = np.array(d2[0][1][:2]), np.array(d2[1][1][:2])
    n_ = (b - a) / np.linalg.norm(b - a)
    perp = np.array([-n_[1], n_[0]])
    if perp @ (np.asarray(task.goal) - np.asarray(task.obj)) < 0:
        perp = -perp
    oracle = np.array([task.start, task.obj, gap - 0.25 * perp,
                       gap + 0.25 * perp, task.goal], float)
    print(f"    oracle blk = {blocked_ids(task, oracle)}")
    ok, reasons = exec_trials(wm, task, oracle, n=20, adaptive=False)
    print(f"    纯跟随: success {ok}/20  reasons={reasons}")
    ok, reasons = exec_trials(wm, task, oracle, n=20, adaptive=True)
    print(f"    自适应执行器: success {ok}/20  reasons={reasons}")

    # ---- 对照：scratch 模式完整 plan+执行 ----
    print("\n--- (4d) scratch 模式 plan+执行（对照） ---")
    scr = GraspAgent(wm, mode="scratch", seed=0)
    b2, r2 = scr.plan(task)
    blk2 = blocked_ids(task, b2["waypoints"])
    print(f"    chosen={b2['name']} blk={len(blk2)} pred={b2['pred_success']:.3f}")
    ok, reasons = exec_trials(wm, task, b2["waypoints"], n=10)
    print(f"    success {ok}/10  reasons={reasons}")

    # ---- 可视化 ----
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6, 6))
        for (cx, cy, r_) in task.obstacles:
            ax.add_patch(plt.Circle((cx, cy), r_, color="#8899aa", zorder=1))
        ax.plot(*np.asarray(task.obj), "o", color="#e8a33d", ms=9, zorder=4, label="obj")
        ax.plot(*np.asarray(task.goal), "*", color="#2a2", ms=13, zorder=4, label="goal")
        ax.plot(*np.asarray(task.start), "s", color="#33c", ms=8, zorder=4, label="start")
        ax.plot(gap[0], gap[1], "x", color="r", ms=11, mew=2.5, zorder=5, label="gap_center")
        styles = ["-", "--", "-."]
        for si, r in enumerate(ranked[:3]):
            wp = np.asarray(r["waypoints"], float)
            ax.plot(wp[:, 0], wp[:, 1], styles[si % 3], lw=1.4, alpha=0.85, zorder=3,
                    label=f"#{si} {r['name'][:28]} blk={len(blocked_ids(task, wp))}")
        ax.plot(oracle[:, 0], oracle[:, 1], ":", color="k", lw=1.8, zorder=3, label="oracle")
        ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05); ax.set_aspect("equal")
        ax.legend(fontsize=7, loc="upper left")
        ax.set_title("trace_e3b test[0] (after fix)", fontsize=10)
        fig.tight_layout()
        fig.savefig("results/trace_e3b_test0.png", dpi=140)
        print("\n[fig] results/trace_e3b_test0.png")
    except Exception as e:
        print(f"[fig skipped] {e}")


if __name__ == "__main__":
    main()
