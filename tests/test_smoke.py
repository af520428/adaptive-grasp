# -*- coding: utf-8 -*-
"""冒烟测试：python tests/test_smoke.py（约 30 秒）"""
import numpy as np

from adaptive_grasp.envs.grasp2d import Grasp2DEnv, Task, validate_task
from adaptive_grasp.envs.layouts import train_layouts
from adaptive_grasp.models.world_model import WorldModelEnsemble, collect_transitions
from adaptive_grasp.planning.candidates import generate_candidates, _seg_blocked
from adaptive_grasp.planning.selector import select_best
from adaptive_grasp.exec.executor import AdaptiveExecutor
from adaptive_grasp.memory.skill_graph import SkillGraph
from adaptive_grasp.agent import GraspAgent


def main():
    # 1) 环境：合法布局 + 单步可跑
    tasks = train_layouts(n=2, seed=11)
    assert all(validate_task(t) for t in tasks)
    env = Grasp2DEnv(tasks[0], seed=0)
    r = env.step(np.array([0.05, 0.0]))
    assert r.obs.shape == (5,)

    # 2) 候选：修复通道必须有效（大多数候选完全可行；修复严格减少碰撞段）
    cands = generate_candidates(tasks[0], seed=1)
    assert len(cands) >= 3
    def n_blocked(task, wp):
        return sum(_seg_blocked(task, wp[i], wp[i + 1]) is not None
                   for i in range(len(wp) - 1))
    clear = sum(1 for c in cands if n_blocked(tasks[0], c.waypoints) == 0)
    assert clear >= 1, "修复后应存在至少一条完全可行的候选"

    # 3) 世界模型训练 + 推演
    trans = collect_transitions(env, n_episodes=8, horizon=120, seed=0)
    wm = WorldModelEnsemble(n_members=2, seed=0)
    wm.train(trans, epochs=60)
    s0 = np.array([*tasks[0].start, *tasks[0].obj, 0.0])
    roll = wm.roll_out(tasks[0], cands[0].waypoints, s0)
    assert 0.0 <= roll["success"] <= 1.0 and 1 <= len(roll["seg_risk"]) <= len(cands[0].waypoints)

    # 4) 选择器 + 自适应执行
    best, ranked = select_best(wm, tasks[0], cands, s0)
    res = AdaptiveExecutor(wm).execute(Grasp2DEnv(tasks[0], seed=3), best["waypoints"],
                                       best["seg_risk"])
    assert res["steps"] > 0 and isinstance(res["success"], bool)

    # 5) 技能图：编译 → 查询 → 写回演化
    g = SkillGraph()
    g.compile(tasks[0], best["waypoints"], True, 100.0)
    assert g.stats()["edges"] >= 1
    qc = g.query(tasks[1])
    # 结构不变量：图搜索带抓取阶段约束，候选必须路过物体邻域（d<0.16）
    for c in qc:
        assert np.min(np.linalg.norm(c.waypoints - np.array(tasks[1].obj), axis=1)) < 0.16
    g.write_back(tasks[1], qc[0].waypoints if qc else best["waypoints"], True, 50.0)

    # 6) 四模式 agent 都能出计划
    for mode in ("scratch", "fixed_bank", "frozen_graph", "evolve_graph"):
        ag = GraspAgent(wm, mode=mode, bank=[(tasks[0], best["waypoints"])],
                        graph=g, seed=0)
        b, _ = ag.plan(tasks[1])
        assert len(b["waypoints"]) >= 2
    print("ALL SMOKE TESTS PASSED")


if __name__ == "__main__":
    main()
