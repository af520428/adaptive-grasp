# -*- coding: utf-8 -*-
"""归因 trace：novel_unfamiliar 上经验模式 0.33 与零预测门误伤 0.93→0.77。

对每个陌生障碍任务打印：
  1) frozen 选中候选的来源/预测/blocked/离物体距离 + 与 scratch 选中对比；
  2) 两者 5 种子真实执行成功率与失败原因；
  3) 零预测门改判统计：按 pred 的 argmax 与按 score 的 argmax 不一致时，
     两边真实成功率各是多少（量化门是帮忙还是添乱）。

结论留档（2026-09-28）：陌生场景全体候选 pred≈0.000（WM 预测坍缩、失去区分度），
选择退化为代价/风险项掷骰子 → 经验模式挑中撞墙路线（frozen 8/30 vs scratch 18/30）。
**负结果**：尝试把 1~4 障碍布局混入 WM 训练数据来治坍缩——失败且更糟：
小模型特征（15 维最近障碍关系量）无法条件化"环境密度"，稠密场景的高频碰撞
把全局危险先验抬高，**熟悉场景预测也坍缩**（E3 0.83→0.00，E1 pairwise 0.48<随机）。
正确的下一步是给 WM 加密度条件特征（障碍数/平均净空）并扩容，或按布局均衡事件流；
在那之前，unfamiliar 0.33 记为已知边界。
运行: python trace_unfamiliar.py
"""
import numpy as np

from adaptive_grasp.agent import GraspAgent
from adaptive_grasp.envs.grasp2d import Grasp2DEnv
from adaptive_grasp.envs.layouts import novel_layouts, train_layouts
from adaptive_grasp.exec.executor import AdaptiveExecutor
from adaptive_grasp.models.world_model import WorldModelEnsemble, collect_transitions
from adaptive_grasp.planning.candidates import douglas_peucker, generate_candidates, _seg_blocked
from adaptive_grasp.planning.selector import score_candidates, select_best

SEEDS = (500, 513, 526, 539, 552)


def n_blk(task, wp):
    return sum(_seg_blocked(task, wp[i], wp[i + 1]) is not None
               for i in range(len(wp) - 1))


def mc(wm, task, wp, seeds=SEEDS):
    ok, reasons = 0, []
    for sd in seeds:
        r = AdaptiveExecutor(wm).execute(Grasp2DEnv(task, seed=sd), wp)
        ok += int(r["success"])
        if not r["success"]:
            reasons.append(str(r["info"].get("fail_reason")))
    return ok, reasons


def main():
    train_tasks = train_layouts(n=5, seed=11)
    tasks = novel_layouts(n=6, seed=88, familiar=False)
    trans = []
    for i, task in enumerate(train_tasks):
        trans += collect_transitions(Grasp2DEnv(task, seed=i), n_episodes=15,
                                     horizon=180, seed=i)
    wm = WorldModelEnsemble(n_members=4, seed=0)
    wm.train(trans, epochs=250)
    print("[wm trained]  n_obs: train=2, unfamiliar test=3")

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
    frozen = GraspAgent(wm, mode="frozen_graph", graph=learner.graph, bank=bank, seed=7)
    scratch = GraspAgent(wm, mode="scratch", seed=7)

    fam_ok = [0, 0]
    scr_ok = [0, 0]
    gate_events = []
    for ti, task in enumerate(tasks):
        s0 = np.array([*task.start, *task.obj, 0.0])
        bf, ranked_f = frozen.plan(task)
        obj = np.asarray(task.obj, float)
        print(f"\n== task {ti} (3 obstacles) ==  frozen选中 {bf['name'][:56]}")
        for r in ranked_f[:5]:
            dmin = float(np.min(np.linalg.norm(np.asarray(r["waypoints"], float) - obj, axis=1)))
            print(f"    {r['name'][:44]:<46} pred={r['pred_success']:.3f} "
                  f"score={r['score']:+.2f} blk={n_blk(task, r['waypoints'])} "
                  f"d_obj={dmin:.2f}")
        ok_f, rs_f = mc(wm, task, bf["waypoints"])
        fam_ok[0] += ok_f; fam_ok[1] += 5
        bs, ranked_s = scratch.plan(task)
        ok_s, rs_s = mc(wm, task, bs["waypoints"])
        scr_ok[0] += ok_s; scr_ok[1] += 5
        print(f"    真实5种子: frozen={ok_f}/5 {rs_f} | scratch({bs['name'][:26]})="
              f"{ok_s}/5 {rs_s}")
        # 零预测门改判：pred 最大者 ≠ score 最大者
        top_pred = max(ranked_s, key=lambda r: r["pred_success"])
        if top_pred["name"] != bs["name"]:
            ok_p, rs_p = mc(wm, task, top_pred["waypoints"])
            gate_events.append((ti, bs["name"][:30], round(ok_s / 5, 2),
                                top_pred["name"][:30], round(ok_p / 5, 2)))
            print(f"    [门改判] score选 {bs['name'][:26]}={ok_s}/5, "
                  f"pred最高 {top_pred['name'][:26]}={ok_p}/5")
    print(f"\n汇总: frozen {fam_ok[0]}/{fam_ok[1]}  scratch {scr_ok[0]}/{scr_ok[1]}")
    print("门改判事件 (task, score选, 其真值, pred选, 其真值):")
    for e in gate_events:
        print("  ", e)


if __name__ == "__main__":
    main()
