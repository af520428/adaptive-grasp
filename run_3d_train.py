# -*- coding: utf-8 -*-
"""3D 验证层训练：MuJoCo 真实转移 → numpy 世界模型 → 校准/排序 sanity。

产物 results/wm3d.npz 供 3D 机制实验（E3b/E2b 类比）复用，避免每次重训。
校准协议：held-out 任务上对每条候选做「WM 想象预测 vs 真实执行」配对，
报告 MAE 与 argmax 命中率（预测最优候选是否真实成功）。
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from adaptive_grasp.envs.grasp2d import Task
from adaptive_grasp.envs.grasp3d import Grasp3DEnv, reachable
from adaptive_grasp.models.world_model import (WorldModelEnsemble,
                                               collect_transitions,
                                               collect_transitions_path)
from adaptive_grasp.planning.candidates import generate_candidates
from run_3d_smoke import GEO, follow

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def layouts(seed, n, with_obs):
    rng = np.random.default_rng(seed)

    def rpos():
        for _ in range(200):
            p = np.array([rng.uniform(-0.34, 0.02), rng.uniform(-0.26, 0.26)])
            if reachable(p, margin=0.06):
                return tuple(p)
    out = []
    for _ in range(n):
        s, o, g = rpos(), rpos(), rpos()
        while np.linalg.norm(np.array(o) - s) < 0.10:
            o = rpos()
        while np.linalg.norm(np.array(g) - o) < 0.12:
            g = rpos()
        obs = []
        if with_obs:
            # 净空须覆盖夹爪半径（gripper_r=0.05）：r+0.09 留 0.04 余量
            clear = GEO["gripper_r"] + 0.04
            for _ in range(rng.integers(1, 3)):
                for _ in range(60):
                    c = np.array([rng.uniform(-0.32, 0.0), rng.uniform(-0.24, 0.24)])
                    r = float(rng.uniform(0.03, 0.05))
                    if all(np.linalg.norm(c - np.array(p)) > r + clear for p in (s, o, g)):
                        obs.append((float(c[0]), float(c[1]), r))
                        break
        out.append(Task(start=s, obj=o, goal=g, obstacles=obs, **GEO))
    return out


def rand_goal(rng, task):
    """随机合法目标：与物体保持搬运距离、避开障碍、可达。"""
    for _ in range(100):
        g = np.array([rng.uniform(-0.34, 0.02), rng.uniform(-0.26, 0.26)])
        if not reachable(g, margin=0.06):
            continue
        if np.linalg.norm(g - np.asarray(task.obj)) < 0.12:
            continue
        clear = GEO["gripper_r"] + 0.04
        if all(np.linalg.norm(g - np.array(c[:2])) > c[2] + clear
               for c in task.obstacles):
            return tuple(g)
    return task.goal


def main():
    t0 = time.time()
    # 60 个训练布局（24 自由 + 36 障碍）：30 布局时 grasp 头仍靠 near/goal
    # 记布局身份（特征交换探针：换训练均值 0.001→0.737）。布局数翻倍让
    # 触发球正样本簇在特征空间重叠，记忆无利可图 → 逼出通用距离边界。
    train_tasks = layouts(11, 24, False) + layouts(12, 36, True)
    test_tasks = layouts(77, 4, True)

    cache = os.path.join(RESULTS, "_trans3d_v4_60.pkl")
    if os.path.exists(cache):
        import pickle
        with open(cache, "rb") as f:
            trans = pickle.load(f)
        print(f"[collect] cached transitions={len(trans)}", flush=True)
    else:
        trans = []
        for i, task in enumerate(train_tasks):
            env = Grasp3DEnv(task, seed=i)
            tr = collect_transitions(env, n_episodes=12, horizon=400, seed=i)
            # 3D 触发区（dist<grasp_r）样本极稀：每条成功路径只贡献 1-2 个抓取样本，
            # 250 epochs 下 MLP 刻不出该薄层 → p_grasp 系统性偏低。稠密增广 30 条。
            paths = [c.waypoints for c in generate_candidates(task)[:3]]
            direct = np.array([task.start, task.obj, task.goal], float)
            paths.append(direct)
            jr = np.random.default_rng(100 + i)
            for _ in range(26):
                mid = direct[1] + jr.normal(0, 0.02, 2)
                paths.append(np.array([direct[0], mid, direct[2]], float))
            # 8 方向接近抓取：覆盖触发球各方向，避免正样本聚成单一方向簇。
            o = np.asarray(task.obj, float)
            for k in range(8):
                ang = 2 * np.pi * k / 8
                app = o + 0.09 * np.array([np.cos(ang), np.sin(ang)])
                paths.append(np.array([task.start, app, task.obj, task.goal], float))
            for wp in paths:
                tr += collect_transitions_path(env, wp, max_steps=400)
            # 目标随机化：同一物体/障碍下换 6 个目标再走干净路径。
            # rel_goal/rel_goal_obj 特征随目标变而抓取标签不变 → 切断
            # 「目标特征=布局身份」的捷径，grasp 头只能依赖 rel_obj 距离。
            gr = np.random.default_rng(200 + i)
            for _ in range(6):
                t2 = Task(start=task.start, obj=task.obj, goal=rand_goal(gr, task),
                          obstacles=task.obstacles, **GEO)
                env2 = Grasp3DEnv(t2, seed=300 + i)
                mid = np.asarray(t2.obj) + gr.normal(0, 0.02, 2)
                wp = np.array([t2.start, mid, t2.goal], float)
                tr += collect_transitions_path(env2, wp, max_steps=400)
            trans += tr
            print(f"[collect] task{i} trans={len(tr)} total={len(trans)} "
                  f"{time.time()-t0:.0f}s", flush=True)
        import pickle
        os.makedirs(RESULTS, exist_ok=True)
        with open(cache, "wb") as f:
            pickle.dump(trans, f)
    wm = WorldModelEnsemble(n_members=4, seed=0, max_step=GEO["max_step"], hidden=16)
    # 触发球全域填充：真实正样本只落在外壳 0.036~0.05（宏步 0.012 从外侧
    # 跨入触发半径的首个查询态），球内无正样本 → MLP 学成环形。把每个真实
    # 触发态复制到全半径 [0.004, grasp_r] 的均匀采样点 + 随机方向（env 语义：
    # 球内任意位置/方向触发抓取），标签/动作不变，物理一致的稠密化。
    from adaptive_grasp.models.world_model import Transition
    jr = np.random.default_rng(42)
    gr = GEO["grasp_r"]
    extra = []
    for t in trans:
        if t.events[0] < 0.5:
            continue
        rel = t._feat[:2]
        dist = np.linalg.norm(rel)
        if dist < 1e-6:
            continue
        for k in range(6):
            # 5/6 集中外壳 [0.6gr, gr]（正样本密度峰值贴近边界 → sigmoid
            # 中点外移到真实触发半径），1/6 覆盖深内防外推塌陷
            nd = jr.uniform(0.6 * gr, gr) if k < 5 else jr.uniform(0.004, 0.6 * gr)
            ang = jr.uniform(-np.pi, np.pi)
            new_rel = nd * np.array([np.cos(ang), np.sin(ang)])
            shift = rel - new_rel
            s1 = t.prev_state.copy(); s1[:2] -= shift
            s2 = t.next_state.copy(); s2[:2] -= shift
            f = t._feat.copy(); f[:2] = new_rel
            extra.append(Transition(s1, t.act.copy(), s2, t.events.copy(), _feat=f))
    trans = trans + extra
    print(f"[augment] ball-fill positives +{len(extra)} -> {len(trans)}", flush=True)
    # grasp 头触发门控 + 门控行特征重采样：头只学球内可靠性（几何触发由
    # roll_out 负责），且门控行的 rel_goal/near 全批随机化 → 布局身份不可读，
    # 头输出平稳可靠性而非距离渐变。球外行保持干净，碰撞头不受损。
    wm.train(trans, epochs=800, grasp_gate_r=GEO["grasp_r"],
             feat_dropout=1.0, drop_dims=list(range(2, 6)) + list(range(7, 15)))
    os.makedirs(RESULTS, exist_ok=True)
    wm.save(os.path.join(RESULTS, "wm3d.npz"))
    print(f"[wm3d trained] transitions={len(trans)} {time.time()-t0:.0f}s", flush=True)

    rows, hits, n_hit = [], 0, 0
    for ti, task in enumerate(test_tasks):
        cands = generate_candidates(task)[:4]
        direct = np.array([task.start, task.obj, task.goal], float)
        paths = [c.waypoints for c in cands] + [direct]
        preds, acts = [], []
        for wp in paths:
            env = Grasp3DEnv(task, seed=500 + ti)
            env.reset()
            s0 = env.state()
            pred = wm.roll_out(task, wp, s0)["success"]
            res, _ = follow(env, wp)
            preds.append(float(pred))
            acts.append(float(res.success))
            rows.append({"task": ti, "pred": round(float(pred), 3),
                         "actual": float(res.success),
                         "reason": res.info.get("fail_reason"),
                         "detail": res.info.get("grasp_detail")})
        best = int(np.argmax(preds))
        hit = acts[best] > 0.5
        n_hit += 1
        hits += int(hit)
        print(f"[calib] task{ti} preds={np.round(preds,2)} actual={acts} "
              f"argmax_hit={hit} {time.time()-t0:.0f}s", flush=True)
    mae = float(np.mean([abs(r["pred"] - r["actual"]) for r in rows]))
    report = {"transitions": len(trans), "calibration_mae": round(mae, 4),
              "argmax_hit_rate": round(hits / max(n_hit, 1), 3),
              "n_paths": len(rows), "rows": rows,
              "wall_time_s": round(time.time() - t0, 1),
              "protocol": "30 train layouts (12 free + 18 obs) x (12 eps x 400 + 6 directed "
                          "+ 38 clean paths incl 8-direction grasp + 6 randomized-goal paths), "
                          "500 epochs; 4 held-out obs layouts x (4 cands + direct) paired exec"}
    with open(os.path.join(RESULTS, "metrics_wm3d.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(f"[done] mae={mae:.3f} argmax_hit={hits}/{n_hit} "
          f"-> results/metrics_wm3d.json ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()