# -*- coding: utf-8 -*-
"""E5 轨迹质量 + 规划时延测量（主张轴 A/C；纯测量，不改算法行为）。

与 E3/E3b 完全同协议（同 WM 训练、同 learner、同种子），每 episode 额外记录：
  路径长度 / 累计转角(平滑度) / 最小净空(夹爪+物体) / 重规划/插点/剪枝次数 /
  调度路点总数 / plan() 墙钟时延。
质量指标主口径 = 成功 episode 子集（失败轨迹被截断，直接平均会误导），附全量均值。
成功率必须与 results/metrics.json E3 / results/metrics_e3b.json 逐格一致（互验门）。

运行: python run_quality.py   → results/metrics_quality.json
"""
import copy
import json
import os
import pickle
import time

import numpy as np

from adaptive_grasp.agent import GraspAgent
from adaptive_grasp.envs.grasp2d import Grasp2DEnv
from adaptive_grasp.envs.hard_layouts import wall_test_layouts, wall_train_layouts
from adaptive_grasp.envs.layouts import novel_layouts, train_layouts
from adaptive_grasp.exec.executor import AdaptiveExecutor
from adaptive_grasp.experiments.run_all import _fair_bank_candidates
from adaptive_grasp.models.world_model import WorldModelEnsemble, collect_transitions
from adaptive_grasp.planning.candidates import douglas_peucker, generate_candidates
from adaptive_grasp.planning.selector import select_best

RESULTS = "results"
MODES = ("scratch", "fixed_bank", "frozen_graph", "evolve_graph")
QUAL_KEYS = ("path_len", "total_turn_deg", "min_clear_grip", "min_clear_obj",
             "steps", "replans", "inserted", "pruned", "wp_scheduled", "plan_time")


class TimedAgent(GraspAgent):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.plan_time = 0.0

    def plan(self, task, k_variants=4):
        t0 = time.perf_counter()
        out = super().plan(task, k_variants)
        self.plan_time += time.perf_counter() - t0
        return out


def traj_metrics(task, res):
    tr = np.asarray(res["traj"])[:, :2]
    d = np.diff(tr, axis=0)
    seg = np.linalg.norm(d, axis=1)
    path_len = float(seg.sum())
    dd = d[seg > 1e-6]
    turn = 0.0
    if len(dd) >= 2:
        a, b = dd[:-1], dd[1:]
        cos = np.clip((a * b).sum(1) /
                      (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)), -1, 1)
        turn = float(np.degrees(np.arccos(cos)).sum())
    obs = np.asarray(task.obstacles, float).reshape(-1, 3)

    def min_clear(pts):
        if len(obs) == 0 or len(pts) == 0:
            return 1.0
        dist = np.linalg.norm(pts[:, None, :] - obs[None, :, :2], axis=2) - obs[None, :, 2]
        return float(dist.min())

    ot = np.asarray(res.get("obj_traj", []))
    return {"path_len": path_len, "total_turn_deg": turn,
            "min_clear_grip": min_clear(tr),
            "min_clear_obj": min_clear(ot[:, :2]) if ot.ndim == 2 and len(ot) else 1.0}


def build_learner(wm, train_tasks):
    """与 run_all.e3_transfer 的学习阶段逐行同参（seed=7/3/51、DP 子采样）。"""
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


def eval_cell(wm, learner, bank, tasks, mode, n_seeds=5, seed0=500):
    graph = copy.deepcopy(learner.graph) if mode in ("frozen_graph", "evolve_graph") else None
    agent = TimedAgent(wm, mode=mode, graph=graph, bank=bank, seed=7) \
        if mode != "fixed_bank" else None
    rows = []
    for ti, task in enumerate(tasks):
        for ep in range(n_seeds):
            seed = seed0 + 13 * ep + ti
            env = Grasp2DEnv(task, seed=seed)
            if mode == "fixed_bank":
                s0 = np.array([*task.start, *task.obj, 0.0])
                t0 = time.perf_counter()
                cands = _fair_bank_candidates(bank, task)
                cands += generate_candidates(task, n_variants=1, seed=seed)
                best, _ = select_best(wm, task, cands, s0)
                pt = time.perf_counter() - t0
                res = AdaptiveExecutor(wm).execute(env, best["waypoints"], best["seg_risk"])
            else:
                agent.seed = seed
                agent.plan_time = 0.0
                res = agent.act(env)
                pt = agent.plan_time
            m = traj_metrics(task, res)
            m.update(success=int(res["success"]), steps=res["steps"],
                     replans=res["replans"], inserted=res["inserted"],
                     pruned=res["pruned"], wp_scheduled=res["wp_scheduled"],
                     plan_time=pt)
            rows.append(m)
    return rows


def mean_ci(vals):
    if not vals:
        return None, [None, None]
    v = np.asarray(vals, float)
    m = float(v.mean())
    h = 1.96 * float(v.std(ddof=1)) / np.sqrt(len(v)) if len(v) > 1 else 0.0
    return round(m, 4), [round(m - h, 4), round(m + h, 4)]


def paired_vs_scratch(rows_mode, rows_scratch):
    """同 (task,seed) 配对、双方都成功的 episode 上逐对差值（mode − scratch）。
    差值 CI 排除 0 才算显著；成功率不同的格配对数会缩水，须并报 n_pairs。"""
    out = {}
    for k in QUAL_KEYS:
        diffs = [a[k] - b[k] for a, b in zip(rows_mode, rows_scratch)
                 if a["success"] and b["success"]]
        m, ci = mean_ci(diffs)
        out[k] = {"n_pairs": len(diffs), "mean_diff": m, "ci95": ci,
                  "n_lower": sum(1 for x in diffs if x < 0),
                  "n_higher": sum(1 for x in diffs if x > 0)}
    return out


def agg(rows):
    n = len(rows)
    ok = sum(r["success"] for r in rows)
    succ_rows = [r for r in rows if r["success"]]
    out = {"n": n, "succ": ok / n, "n_succ": len(succ_rows)}
    for k in QUAL_KEYS:
        m, ci = mean_ci([r[k] for r in succ_rows])
        out[k] = {"succ_mean": m, "succ_ci95": ci,
                  "all_mean": round(float(np.mean([r[k] for r in rows])), 4)}
    return out


def crosscheck(cells, ref_path, ref_key):
    with open(ref_path, encoding="utf-8") as f:
        ref = json.load(f)
    ref_modes = ref[ref_key]["modes"] if ref_key else ref["modes"]
    bad = []
    for name, entry in cells.items():
        r = ref_modes.get(name)
        if r is None or abs(r["succ"] - entry["succ"]) > 1e-9:
            bad.append((name, entry["succ"], None if r is None else r["succ"]))
    return bad


def main():
    t0 = time.time()
    train_tasks = train_layouts(n=5, seed=11)
    trans = []
    for i, task in enumerate(train_tasks):
        trans += collect_transitions(Grasp2DEnv(task, seed=i), n_episodes=15,
                                     horizon=180, seed=i)
    wm = WorldModelEnsemble(n_members=4, seed=0)
    wm.train(trans, epochs=250)
    print(f"[wm] transitions={len(trans)}  {time.time()-t0:.0f}s", flush=True)

    cells = {}
    rows_by_cell = {}
    learner, bank = build_learner(wm, train_tasks)
    for set_name, tasks in (("novel_familiar", novel_layouts(n=6, seed=77, familiar=True)),
                            ("novel_unfamiliar", novel_layouts(n=6, seed=88, familiar=False))):
        for mode in MODES:
            rows = eval_cell(wm, learner, bank, tasks, mode)
            name = f"{set_name}/{mode}"
            cells[name] = agg(rows)
            rows_by_cell[name] = rows
            e = cells[name]
            print(f"  {set_name}/{mode:<13} succ={e['succ']:.2f} "
                  f"len={e['path_len']['succ_mean']} turn={e['total_turn_deg']['succ_mean']} "
                  f"plan_ms={1000*e['plan_time']['all_mean']:.1f}  "
                  f"{time.time()-t0:.0f}s", flush=True)
    bad = crosscheck(cells, os.path.join(RESULTS, "metrics.json"), "E3_transfer")
    print(f"[互验 E3] {'一致' if not bad else '不一致: %s' % bad}", flush=True)

    with open(os.path.join(RESULTS, "_wm_wall_6_21.pkl"), "rb") as f:
        wm_wall = pickle.load(f)
    learner_w, bank_w = build_learner(wm_wall, wall_train_layouts(6, 21))
    wall_cells = {}
    wall_rows = {}
    for mode in MODES:
        rows = eval_cell(wm_wall, learner_w, bank_w, wall_test_layouts(6, 33), mode)
        wall_cells[f"novel_familiar/{mode}"] = agg(rows)
        wall_rows[mode] = rows
        e = wall_cells[f"novel_familiar/{mode}"]
        print(f"  wall/{mode:<13} succ={e['succ']:.2f} "
              f"len={e['path_len']['succ_mean']} turn={e['total_turn_deg']['succ_mean']} "
              f"plan_ms={1000*e['plan_time']['all_mean']:.1f}  "
              f"{time.time()-t0:.0f}s", flush=True)
    bad_w = crosscheck(wall_cells, os.path.join(RESULTS, "metrics_e3b.json"), None)
    print(f"[互验 E3b] {'一致' if not bad_w else '不一致: %s' % bad_w}", flush=True)

    paired = {}
    for set_name in ("novel_familiar", "novel_unfamiliar"):
        base = rows_by_cell[f"{set_name}/scratch"]
        for mode in MODES[1:]:
            paired[f"{set_name}/{mode}"] = paired_vs_scratch(
                rows_by_cell[f"{set_name}/{mode}"], base)
    for mode in MODES[1:]:
        paired[f"wall/{mode}"] = paired_vs_scratch(
            wall_rows[mode], wall_rows["scratch"])

    out = {"protocol": "E3/E3b 同协议同种子；质量指标主口径=成功episode；"
                       "mean±1.96*se；paired=同(task,seed)双成功逐对差值(mode−scratch)；"
                       "plan_time 含 belief 重规划（本实验 belief 关）",
           "e3": cells, "e3b": wall_cells, "paired_vs_scratch": paired,
           "rows": {**rows_by_cell, **{f"wall/{m}": r for m, r in wall_rows.items()}},
           "crosscheck_e3_ok": not bad, "crosscheck_e3b_ok": not bad_w,
           "meta": {"wall_time_s": round(time.time() - t0, 1)}}
    with open(os.path.join(RESULTS, "metrics_quality.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"[done] results/metrics_quality.json ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()