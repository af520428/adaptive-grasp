# -*- coding: utf-8 -*-
"""集成局部世界模型：指令运动视为已知，仅学习不确定的物体动力学 + 事件概率。

输出头（夹爪由控制器指令驱动，属已知量，不预测）：
  回归: Δ[ox, oy]                              —— 物体位移（跟随动力学）
  分类: [p_grasp, p_gcollide, p_ocollide, p_arrive] —— 事件概率

用途：
  1) 对候选路径做想象推演 → 预测成功率/代价（预测验证选路）
  2) 输出逐段风险 = 集成分歧（认知不确定性）+ 预测失败率 → 驱动自适应插点
  3) 预测-观测偏差 → 执行期在线校验与局部恢复
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from ..envs.grasp2d import Grasp2DEnv, Task, task_state_features
from .mlp import MLP

N_REG, N_CLS = 2, 4


@dataclass
class Transition:
    prev_state: np.ndarray  # (5,) [gx,gy,ox,oy,hold]
    act: np.ndarray         # (2,)
    next_state: np.ndarray  # (5,)
    events: np.ndarray      # (4,) [grasp, gcoll, ocoll, arrive]
    _feat: np.ndarray = None  # (15,) 采集时算好的关系化特征


def collect_transitions(env: Grasp2DEnv, n_episodes=120, horizon=220,
                        seed=0, mix_scripted=True) -> List[Transition]:
    """在真环境中收集 (特征, 动作, 下一状态, 事件) 训练数据。

    混合随机游走 + 朝目标/物体的脚本动作，保证世界模型见过各阶段。
    """
    rng = np.random.default_rng(seed)
    env.reset()
    trans: List[Transition] = []

    def record(a, s):
        feat = task_state_features(env.task, s)
        res = env.step(a)
        s2 = res.obs
        ev = np.zeros(4)
        ev[0] = float(res.info.get("grasp_attempt_p") is not None and s2[4] > 0.5)
        ev[1] = float(res.info.get("fail_reason") == "gripper_collision")
        ev[2] = float(res.info.get("fail_reason") == "object_collision")
        ev[3] = float(res.success)
        trans.append(Transition(s.copy(), a, s2.copy(), ev, _feat=feat))
        return s2, res

    # 定向抓取尝试：从 8 个方向接近物体（干净的 p_grasp 监督信号）
    for ep in range(max(6, n_episodes // 4)):
        env.reset()
        s = env.state()
        ang = 2 * np.pi * ep / 8
        # 停靶点偏移：2D 沿用原字面量 4.375（途中穿越抓取半径即触发）；
        # 3D 4.375*0.012=0.0525>grasp_r=0.05 → 停在半径外永不触发，改 1.5 倍。
        off = 4.375 if not env.task.rigid_carry else 1.5
        for t in range(horizon // 2):
            wp = np.asarray(env.obj) - env.MAX_STEP * off * np.array([np.cos(ang), np.sin(ang)])
            d = wp - s[:2]
            n = np.linalg.norm(d)
            a = d / max(n, 1e-9) * env.MAX_STEP if n > 1e-9 else np.zeros(2)
            s, res = record(a, s)
            if res.done:
                break
    for ep in range(n_episodes):
        env.reset()
        s = env.state()
        scripted = rng.random() < 0.5  # 一半轨迹做「接近→抓→搬运→停留」脚本
        for t in range(horizon):
            near_tgt = scripted and (
                (s[4] < 0.5 and np.linalg.norm(s[:2] - env.obj) < env.MAX_STEP * 0.625) or
                (s[4] > 0.5 and np.linalg.norm(s[2:4] - np.asarray(env.task.goal)) < env.MAX_STEP * 1.25))
            if near_tgt:
                a = np.zeros(2)  # 终点沉降行为入分布
            elif rng.random() < (0.2 if scripted else 0.55):
                a = rng.normal(0, env.MAX_STEP * 0.7, 2)
            else:
                tgt = env.obj if (s[4] < 0.5 or rng.random() < 0.5) else np.asarray(env.task.goal)
                d = np.asarray(tgt) - s[:2]
                n = np.linalg.norm(d)
                a = d / max(n, 1e-9) * env.MAX_STEP * rng.uniform(0.6, 1.0)
            feat = task_state_features(env.task, s)
            res = env.step(a)
            s2 = res.obs
            ev = np.zeros(4)
            ev[0] = float(res.info.get("grasp_attempt_p") is not None and s2[4] > 0.5)
            ev[1] = float(res.info.get("fail_reason") == "gripper_collision")
            ev[2] = float(res.info.get("fail_reason") == "object_collision")
            ev[3] = float(res.success)
            trans.append(Transition(s.copy(), a, s2.copy(), ev, _feat=feat))
            s = s2
            if res.done:
                break
    return trans


def collect_transitions_path(env: Grasp2DEnv, waypoints, max_steps=400) -> List[Transition]:
    """沿给定路标点真实执行并记录转移（探针用：稠密场景下比随机游走更安全、信息更干净）。"""
    env.reset()
    s = env.state()
    wp = [np.asarray(w, float) for w in waypoints]
    # 推进阈值须小于抓取半径：2D 字面量 0.025<0.14 ✓；3D 若沿用 0.025，
    # 距物体 25mm 就转向目标（>grasp_r 外沿）→ 永远不触发抓取、正样本归零。
    adv = 0.025 if not env.task.rigid_carry else env.MAX_STEP * 0.25
    trans: List[Transition] = []
    steps = 0
    while steps < max_steps:
        if len(wp) > 1 and np.linalg.norm(s[:2] - wp[1]) < adv:
            wp = wp[1:]
            continue
        tgt = wp[1] if len(wp) > 1 else wp[-1]
        d = np.asarray(tgt) - s[:2]
        n = np.linalg.norm(d)
        a = d / max(n, 1e-9) * min(n, env.MAX_STEP)
        feat = task_state_features(env.task, s)
        res = env.step(a)
        s2 = res.obs
        ev = np.zeros(4)
        ev[0] = float(res.info.get("grasp_attempt_p") is not None and s2[4] > 0.5)
        ev[1] = float(res.info.get("fail_reason") == "gripper_collision")
        ev[2] = float(res.info.get("fail_reason") == "object_collision")
        ev[3] = float(res.success)
        trans.append(Transition(s.copy(), a, s2.copy(), ev, _feat=feat))
        s = s2
        steps += 1
        if res.done:
            break
    return trans


class WorldModelEnsemble:
    """K 个成员投票；分歧=认知不确定性=高风险信号。"""

    def __init__(self, n_members=4, feat_dim=15, hidden=64, seed=0, belief_dim=0,
                 max_step=Grasp2DEnv.MAX_STEP):
        self.members = [MLP(feat_dim + 2, N_REG, N_CLS, hidden=hidden, seed=seed + i,
                            belief_dim=belief_dim)
                        for i in range(n_members)]
        self.feat_dim = feat_dim
        self.max_step = max_step   # 回归头归一化尺度（2D=0.08 / 3D 米制另给）
        # SCOUT 式共享 belief（FiLM gamma/beta）：部署期权重冻结，只更新它
        self.belief_dim = belief_dim
        self.belief = np.zeros(2 * belief_dim)

    def reset_belief(self):
        self.belief = np.zeros(2 * self.belief_dim)
        for m in self.members:
            m.gamma = np.zeros(self.belief_dim)
            m.beta = np.zeros(self.belief_dim)
            m.bm = {k: np.zeros(self.belief_dim) for k in ("gamma", "beta")}
            m.bv = {k: np.zeros(self.belief_dim) for k in ("gamma", "beta")}
            m.bstep_cnt = 0

    def save(self, path):
        d = {"n_members": len(self.members), "feat_dim": self.feat_dim,
             "hidden": self.members[0].W1.shape[1], "belief_dim": self.belief_dim,
             "max_step": self.max_step}
        for i, m in enumerate(self.members):
            for k in m.params:
                d[f"m{i}_{k}"] = getattr(m, k)
        np.savez(path, **d)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        wm = cls(n_members=int(d["n_members"]), feat_dim=int(d["feat_dim"]),
                 hidden=int(d["hidden"]), belief_dim=int(d["belief_dim"]),
                 max_step=float(d["max_step"]))
        for i, m in enumerate(wm.members):
            for k in m.params:
                setattr(m, k, d[f"m{i}_{k}"])
        return wm

    def adapt_belief(self, trans: List[Transition], steps=30, lr=1e-2):
        """测试期适应：用真实转移的预测误差对共享 belief 做 Adam 下降（权重不动）。

        返回 (适应前 loss, 适应后 loss)；belief_dim=0 或无数据时返回 None。
        """
        if self.belief_dim == 0 or not trans:
            return None
        x = np.stack([np.concatenate([t._feat, t.act]) for t in trans])
        y_reg = np.stack([(t.next_state[2:4] - t.prev_state[2:4]) / self.max_step
                          for t in trans])
        y_cls = np.stack([t.events for t in trans])
        k = self.belief_dim
        loss0 = float(np.mean([m.belief_loss_and_grads(x, y_reg, y_cls, self.belief)[0]
                               for m in self.members]))
        for _ in range(steps):
            gs = [m.belief_loss_and_grads(x, y_reg, y_cls, self.belief)[1]
                  for m in self.members]
            avg = {key: np.mean([g[key] for g in gs], axis=0) for key in ("gamma", "beta")}
            for m in self.members:
                m.gamma = self.belief[:k].copy()
                m.beta = self.belief[k:].copy()
                m.belief_adam_step(avg, lr=lr)
            self.belief = np.concatenate([self.members[0].gamma, self.members[0].beta])
        loss1 = float(np.mean([m.belief_loss_and_grads(x, y_reg, y_cls, self.belief)[0]
                               for m in self.members]))
        return loss0, loss1

    # ---------- 训练 ----------
    def train(self, trans: List[Transition], epochs=250, lr=1e-3, verbose=False,
              feat_dropout=0.0, drop_dims=None, drop_on_cls=None, pos_weight=None,
              drop_all_rows=False, grasp_gate_r=None):
        x = np.stack([np.concatenate([t._feat, t.act]) for t in trans])
        y_reg = np.stack([(t.next_state[2:4] - t.prev_state[2:4]) / self.max_step for t in trans])  # 归一化，平衡损失量级
        y_cls = np.stack([t.events for t in trans])
        # 3D grasp 头触发门控：触发是已知几何（dist<grasp_r 必触发，roll_out
        # 已几何检查），头只学「触发后成功概率」。仅「未抓(hold<0.5)且球内」
        # 的样本训练 grasp 头：球外不触发、搬运态(hold=1)贴物体但不新抓，
        # 这两类 grasp 维权重 0，避免逼 MLP 刻阶跃或被搬运负样本拉低。
        scw = None
        if grasp_gate_r is not None:
            dist = np.linalg.norm(x[:, :2], axis=1)
            scw = np.ones_like(y_cls)
            scw[:, 0] = ((dist < grasp_gate_r) & (x[:, 6] < 0.5)).astype(float)
        losses = [m.train(x, y_reg, y_cls, epochs=epochs, lr=lr, verbose=verbose,
                          feat_dropout=feat_dropout, drop_dims=drop_dims,
                          drop_on_cls=drop_on_cls, pos_weight=pos_weight,
                          drop_all_rows=drop_all_rows, sample_cls_weight=scw)
                  for m in self.members]
        return float(np.mean(losses))

    # ---------- 单步预测 ----------
    def predict_step(self, task: Task, s: np.ndarray, a: np.ndarray):
        """返回 (物体位移 dobj(2,), 事件概率(4,), 成员事件概率)。夹爪运动为指令已知量。"""
        feat = task_state_features(task, s)
        x = np.concatenate([feat, a])[None, :]
        ds, ps = [], []
        for m in self.members:
            d, p = m.predict(x)
            ds.append(d[0]); ps.append(p[0])
        return np.clip(np.mean(ds, 0), -1.2, 1.2) * self.max_step, np.mean(ps, 0), np.stack(ps)

    # ---------- 想象推演 ----------
    def roll_out(self, task: Task, waypoints: np.ndarray, s0: np.ndarray,
                 max_steps=400, deterministic=True):
        """沿稀疏路标点序列想象执行，返回预测轨迹、逐段风险与总体成功概率。

        success = P(抓到) * Π(1-逐步危险) * P(到达)；
        逐段风险 = 段内失败概率 + 0.5*集成分歧（认知不确定性）。
        几何常量读 task 协议字段（2D/3D 共用）。
        """
        s = s0.copy()
        traj = [s.copy()]
        seg_risk, seg_len = [], []
        cur_fail = 0.0
        p_grasp_so_far = 0.0
        grasped = False           # 想象中一旦进入抓取半径即提交（期望概率单独累计）
        wi, step_in_seg, fail_in_seg, agree_in_seg, total_steps = 0, 0, 0.0, 0.0, 0
        while wi < len(waypoints) and total_steps < max_steps:
            tgt = np.asarray(waypoints[wi], float)
            d = tgt - s[:2]
            dist = np.linalg.norm(d)
            if dist < task.max_step * 0.125:  # 到达当前路标点，结算该段
                seg_risk.append(min(1.0, fail_in_seg + agree_in_seg))
                seg_len.append(max(step_in_seg, 1))
                wi += 1
                step_in_seg, fail_in_seg, agree_in_seg = 0, 0.0, 0.0
                continue
            a = d / max(dist, 1e-9) * min(dist, task.max_step)
            if not deterministic:
                a = a + np.random.default_rng(1000 + total_steps).normal(0, 0.004, 2)
            dobj, probs, all_p = self.predict_step(task, s, a)
            p_grasp, p_gcol, p_ocol, p_arr = probs
            spread = float(np.std(all_p[:, 0] + all_p[:, 2]))
            g_new = s[:2] + a                      # 夹爪：指令积分（已知）
            # 3D 触发语义对齐环境：动作前检查当前位置（grasp3d.step 同）。
            # 旧版查 g_new（动作后）→ 查询态落在训练触发球外 1 个 max_step，
            # grasp 头预测≈0（p_grasp 结构性归零根因之一）。2D 沿用原语义。
            trig_pos = s[:2] if task.rigid_carry else g_new
            if not grasped and np.linalg.norm(trig_pos - s[2:4]) < task.grasp_r:
                p_grasp_so_far = 1.0 - (1.0 - p_grasp_so_far) * (1.0 - p_grasp)
                grasped = True
            hazard = min(p_gcol + (p_ocol if grasped else 0.0), 1.0)
            cur_fail = 1.0 - (1.0 - cur_fail) * (1.0 - hazard)
            fail_in_seg = 1.0 - (1.0 - fail_in_seg) * (1.0 - hazard)  # 复合累积
            agree_in_seg = max(agree_in_seg, 0.5 * spread)
            if grasped and task.rigid_carry:
                # 刚体夹持：物体与夹爪保持抓取偏移同步平移（真实接触物理如此），
                # 避免「指令积分夹爪 + 学习滞后物体」在 κ<1 伺服下偏移发散。
                o_new = g_new + (s[2:4] - s[:2])
            else:
                o_new = s[2:4] + (dobj if grasped else np.zeros(2))  # 物体：模型预测
            s = np.array([*g_new, *o_new, 1.0 if grasped else 0.0])
            if not np.all(np.isfinite(s)) or np.abs(s[:4]).max() > 3.0:
                cur_fail = 1.0  # 想象发散 = 预测不可信 = 高风险
                break
            traj.append(s.copy())
            step_in_seg += 1
            total_steps += 1
        if step_in_seg > 0:
            seg_risk.append(min(1.0, fail_in_seg + agree_in_seg))
            seg_len.append(step_in_seg)

        # 终点沉降：夹爪停住，让物体（一阶滞后）收敛到夹爪，再评估到达
        if grasped and cur_fail < 1.0 and not task.rigid_carry:
            for _ in range(12):
                dobj, _, _ = self.predict_step(task, s, np.zeros(2))
                s[2:4] = s[2:4] + dobj

        final_obj = traj[-1][2:4] if not grasped else s[2:4]
        if not np.all(np.isfinite(final_obj)) or np.abs(final_obj).max() > 3.0:
            return {"traj": np.array(traj), "success": 0.0, "fail_accum": 1.0,
                    "p_grasp": float(p_grasp_so_far), "p_arrive": 0.0,
                    "seg_risk": np.array(seg_risk + [1.0]), "seg_len": np.array(seg_len),
                    "cost": float(sum(np.linalg.norm(np.asarray(w1) - np.asarray(w0))
                                      for w0, w1 in zip(waypoints[:-1], waypoints[1:])))}
        dist_goal = np.linalg.norm(final_obj - np.asarray(task.goal))
        p_arrive = float(np.clip(np.exp(-max(dist_goal - task.goal_r, 0.0)
                                      / (task.max_step * 0.625)), 0.0, 1.0))
        success = (1.0 - cur_fail) * p_grasp_so_far * p_arrive
        return {
            "traj": np.array(traj),
            "success": float(success),
            "fail_accum": float(cur_fail),
            "p_grasp": float(p_grasp_so_far),
            "p_arrive": p_arrive,
            "seg_risk": np.array(seg_risk),
            "seg_len": np.array(seg_len),
            "cost": float(sum(np.linalg.norm(np.asarray(w1) - np.asarray(w0))
                              for w0, w1 in zip(waypoints[:-1], waypoints[1:]))),
        }
