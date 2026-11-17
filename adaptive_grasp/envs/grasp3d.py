# -*- coding: utf-8 -*-
"""MuJoCo 3D 验证层：与 Grasp2DEnv 同接口的抓取-搬运环境。

任务空间 = 桌面顶视 XY（状态仍为 [ee_x, ee_y, obj_x, obj_y, hold]），
z 由相位自动机管理（接近高度 → 下降抓取 → 提升 → 搬运高度）。
算法栈（候选/选择/执行/技能图/世界模型）零改动共用；世界模型在这里
学到的是真实接触物理涌现的物体动力学与抓取事件，而非手写滞后/噪声公式。

抓取物理（诚实性红线）：
  · grasp_mode="friction"（默认）：纯摩擦接触抓取，双指接触确认才算持有，
    提升/搬运中滑落即失败；
  · grasp_mode="weld"：双指接触确认后激活 weld 约束（物体仍是动力学体、
    无瞬移、开爪即释放）——接触触发 weld 是操作文献公开承认的抓取抽象，
    与运动学 attach 瞬移有本质区别；使用时必须在论文中披露。
障碍 = 桌面上的竖直圆柱（XY 投影圆 + 高度），搬运高度低于柱顶 ⇒ 与 2D 圆障碍语义一致。
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

import mujoco

from .grasp2d import StepResult, Task
from .ik3d import ARM_JOINTS, DOWN, pose_ik

TABLE_TOP = 0.645
CUBE_HALF = 0.015
REST_Z = TABLE_TOP + CUBE_HALF
CARRY_Z = TABLE_TOP + 0.10
LIFT_Z = TABLE_TOP + 0.115
OPEN_G = [0.02, 0.02]   # 开指扫掠半径=0.02+0.02+0.011≈0.051≈gripper_r 协议值；
# 0.04 时扫掠 0.071 → 规划净空 0.0575 不足，开指接近必擦柱（task3 根因）
CLOSE_G = [-0.006, -0.006]
BASE_XY = np.array([-0.55, 0.0])
GEO3D = dict(gripper_r=0.05, obj_r=0.021, grasp_r=0.05, goal_r=0.06,
             max_step=0.012, obstacle_h=0.16, rigid_carry=True,
             bounds=((-0.36, -0.28), (0.04, 0.28)))
GRIP_GEOMS = {"finger1_geom", "finger2_geom", "gbase_geom", "wrist_geom", "wrist_roll_geom"}
_XML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "scene3d.xml")


def reachable(xy, margin=0.03):
    return np.hypot(xy[0] - BASE_XY[0], xy[1] - BASE_XY[1]) < 0.60 - margin


class Grasp3DEnv:
    def __init__(self, task: Task, seed: int = 0, noise_std: float = 0.0015,
                 max_steps: int = 400, kicks=None, grasp_mode: str = "friction"):
        assert grasp_mode in ("friction", "weld")
        self.task = task
        self.rng = np.random.default_rng(seed)
        self.noise_std = noise_std
        self.max_steps = max_steps
        self.kicks = list(kicks or [])
        self.grasp_mode = grasp_mode
        self._sync_geo()
        self._build_model()
        self.reset()

    def _sync_geo(self):
        self.GRIPPER_R = self.task.gripper_r
        self.OBJ_R = self.task.obj_r
        self.GRASP_R = self.task.grasp_r
        self.GOAL_R = self.task.goal_r
        self.MAX_STEP = self.task.max_step

    # ---------- 场景 ----------
    def _build_model(self):
        with open(_XML, encoding="utf-8") as f:
            xml = f.read()
        obs_xml = []
        for i, (cx, cy, r) in enumerate(self.task.obstacles):
            h = self.task.obstacle_h
            obs_xml.append(
                f'<geom name="obs{i}" type="cylinder" size="{r} {h/2}" '
                f'pos="{cx} {cy} {TABLE_TOP + h/2}" rgba="0.55 0.58 0.65 1" '
                f'friction="0.8 0.005 0.0001"/>')
        gx, gy = self.task.goal
        goal_xml = (f'<geom name="goal_zone" type="cylinder" size="{self.GOAL_R} 0.004" '
                    f'pos="{gx} {gy} {TABLE_TOP + 0.004}" rgba="0.2 0.8 0.3 0.45" '
                    f'contype="0" conaffinity="0"/>')
        xml = xml.replace("<!--OBSTACLES-->", "\n    ".join(obs_xml))
        xml = xml.replace("<!--GOAL-->", goal_xml)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.arm_ids = [self.model.joint(n).id for n in ARM_JOINTS]
        self.grip_ids = [self.model.joint(n).id for n in ("f1", "f2")]
        self.arm_dofs = self.model.jnt_dofadr[self.arm_ids]
        self.ee_id = self.model.site("ee").id
        self.cube_adr = self.model.jnt_qposadr[self.model.joint("cube_root").id]
        self.cube_dadr = self.model.jnt_dofadr[self.model.joint("cube_root").id]
        self.weld_id = self.model.eq("grasp_weld").id
        self.obs_geoms = {self.model.geom(f"obs{i}").id for i in range(len(self.task.obstacles))}
        self.cube_geom = self.model.geom("cube_geom").id
        self.grip_geom_ids = {self.model.geom(n).id for n in GRIP_GEOMS}
        self._home = np.array([0.0, 0.55, 1.15, 1.15, 0.0, 0.0])
        self.Kp = np.array([800.0, 800.0, 800.0, 500.0, 350.0, 300.0])
        self.Kd = np.array([56.0, 56.0, 56.0, 44.0, 36.0, 32.0])

    # ---------- 控制 ----------
    def _servo(self, q_target, grip, n_steps):
        """计算力矩（惯量解耦 PD）伺服 n_steps 个物理步。"""
        q_t = np.asarray(q_target, float)
        nv = self.model.nv
        M = np.zeros((nv, nv))
        for _ in range(n_steps):
            q = self.data.qpos[self.arm_ids]
            dq = self.data.qvel[self.arm_dofs]
            mujoco.mj_fullM(self.model, self.data, M)
            Marm = M[np.ix_(self.arm_dofs, self.arm_dofs)]
            qdd = self.Kp * (q_t - q) - self.Kd * dq
            tau = Marm @ qdd + self.data.qfrc_bias[self.arm_dofs]
            lo, hi = self.model.actuator_ctrlrange[self.arm_ids][:, 0], \
                self.model.actuator_ctrlrange[self.arm_ids][:, 1]
            self.data.ctrl[self.arm_ids] = np.clip(tau, lo, hi)
            self.data.ctrl[self.grip_ids] = np.asarray(grip, float)
            mujoco.mj_step(self.model, self.data)

    def _goto(self, pos, grip, n_steps=12, ik_iter=60, target_mat=DOWN, yaw_lock=False):
        """默认顶视姿态约束（yaw 自由+限幅降权）：纯位置 IK 会任由夹爪倾斜，
        指垫扫掠半径远超 gripper_r → 净空充足仍撞柱；倾斜夹持还诱发滑落。
        抓取序列（_center/下降）例外用纯位置：姿态修正会移动 ee xy，
        与毫米级居中互相追逐 → 偏心抓（实测 16/20 vs 混合 20/20）。"""
        q = pose_ik(self.model, self.data, np.asarray(pos, float),
                    target_mat=target_mat, max_iter=ik_iter, yaw_lock=yaw_lock)
        self._servo(q, grip, n_steps)

    def _center(self, z, grip, rounds=8, tol=0.0015, ik_iter=120, yaw_lock=False):
        """水平居中直到收敛：指垫 x 向半宽仅 7mm，闭合会把偏置放大 ~2 倍
        （3mm→6mm，垫重叠仅 1mm）→ 搬运中旋转弹出。tol=1.5mm + 偏心 5mm
        即时 abort：边缘抓宁可诚实判失败，不留到搬运中滑落（不可预测）。"""
        for _ in range(rounds):
            c = self._cube_pos()
            ee = self.ee_pos()
            if np.linalg.norm(ee[:2] - c[:2]) < tol and abs(ee[2] - z) < tol:
                return True
            self._goto([c[0], c[1], z], grip, 40, ik_iter=ik_iter,
                       target_mat=DOWN if yaw_lock else None, yaw_lock=yaw_lock)
        c = self._cube_pos()
        ee = self.ee_pos()
        return np.linalg.norm(ee[:2] - c[:2]) < 2 * tol

    def ee_pos(self):
        return self.data.site_xpos[self.ee_id].copy()

    def _cube_pos(self):
        return self.data.xpos[self.model.body("cube").id].copy()

    def _finger_contacts(self):
        hit = set()
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = c.geom1, c.geom2
            if self.cube_geom not in (g1, g2):
                continue
            other = g2 if g1 == self.cube_geom else g1
            if other in self.grip_geom_ids:
                hit.add(other)
        return hit

    def _collision_event(self):
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = {c.geom1, c.geom2}
            if pair & self.obs_geoms:
                if pair & self.grip_geom_ids:
                    return "gripper_collision"
                if self.cube_geom in pair and self.holding:
                    return "object_collision"
        return None

    # ---------- 生命周期 ----------
    def reset(self, task: Optional[Task] = None):
        if task is not None:
            self.task = task
            self._sync_geo()
            self._build_model()
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.arm_ids] = self._home
        self.data.qpos[self.grip_ids] = OPEN_G
        self.data.ctrl[self.arm_ids] = 0.0
        self.data.ctrl[self.grip_ids] = OPEN_G
        self.data.qpos[self.cube_adr:self.cube_adr + 3] = [*self.task.obj, REST_Z]
        self.data.qpos[self.cube_adr + 3:self.cube_adr + 7] = [1, 0, 0, 0]
        self.data.eq_active[self.weld_id] = 0
        mujoco.mj_forward(self.model, self.data)
        self._servo(self._home, OPEN_G, 40)   # 物体沉降
        # 2D 语义对齐：初始夹爪位于 task.start 上方（不计步数）。
        # 否则 ee 恒在 home 构型处，布局只避 s/o/g 不避 home → 首步即撞。
        sx, sy = self.task.start
        self._goto([sx, sy, CARRY_Z], OPEN_G, n_steps=120, ik_iter=120)
        self.holding = False
        self.phase = "approach"
        self.z_cur = CARRY_Z
        self.t = 0
        self.traj = [self.state()]
        self.obj_traj = [self._cube_pos()[:2].copy()]
        return self.state()

    def state(self) -> np.ndarray:
        ee = self.ee_pos()
        o = self._cube_pos()
        return np.array([ee[0], ee[1], o[0], o[1], 1.0 if self.holding else 0.0])

    @property
    def obj(self):
        return self._cube_pos()[:2].copy()

    # ---------- 抓取序列（一个宏步内完成） ----------
    def _try_grasp(self):
        o = self._cube_pos()
        gz = REST_Z + 0.002
        # 先在接近高度水平居中：开指内净空仅 ~0.016，偏置下降会压到立方体顶面
        ee = self.ee_pos()
        self._center(ee[2], OPEN_G, rounds=20, yaw_lock=True)
        o = self._cube_pos()
        self._goto([o[0], o[1], gz], OPEN_G, n_steps=60, ik_iter=120,
                   target_mat=DOWN, yaw_lock=True)
        if not self._center(gz, OPEN_G, rounds=20, yaw_lock=True):
            self.grasp_detail = "center_fail"
            return False   # 居中不收敛 ⇒ 偏心抓必滑，诚实判失败
        q_hold = self.data.qpos[self.arm_ids].copy()
        for g in (0.02, 0.008, 0.004, 0.0):
            self._servo(q_hold, [g, g], 25)
        self._servo(q_hold, CLOSE_G, 40)
        hit = self._finger_contacts()
        f1 = self.model.geom("finger1_geom").id
        f2 = self.model.geom("finger2_geom").id
        if f1 in hit and f2 in hit:
            c = self._cube_pos()
            ee = self.ee_pos()
            if np.linalg.norm(c[:2] - ee[:2]) > 0.005:
                self.grasp_detail = "eccentric"
                return False   # 双接触但偏心：pad 重叠不足，搬运必滑
            self.holding = True
            self.phase = "lift"
            if self.grasp_mode == "weld":
                self.data.eq_active[self.weld_id] = 1
            return True
        self.grasp_detail = "no_contact"
        return False

    # ---------- 主循环 ----------
    def step(self, action: np.ndarray) -> StepResult:
        info: dict = {"phase": 2 if self.holding else 0}
        a = np.asarray(action, float).reshape(2)
        n = np.linalg.norm(a)
        if n > self.MAX_STEP:
            a = a / n * self.MAX_STEP
        a = a + self.rng.normal(0, self.noise_std, 2)

        if not self.holding and self.phase == "approach":
            ee = self.ee_pos()
            o = self._cube_pos()
            if np.linalg.norm(ee[:2] - o[:2]) < self.GRASP_R:
                info["grasp_attempt_p"] = 1.0
                if not self._try_grasp():
                    info["fail_reason"] = "grasp_failure"
                    info["grasp_detail"] = getattr(self, "grasp_detail", "?")
                    return StepResult(self.state(), -1.0, True, False, info)
                info["phase"] = 2
                self.t += 1
                self.traj.append(self.state())
                self.obj_traj.append(self._cube_pos()[:2].copy())
                return StepResult(self.state(), 0.0, False, False, info)

        if self.phase == "lift":
            self.z_cur = min(self.z_cur + 0.012, LIFT_Z)
            if self.z_cur >= LIFT_Z - 1e-6:
                self.phase = "carry"
        zt = LIFT_Z if self.phase == "carry" else (
            self.z_cur if self.phase == "lift" else CARRY_Z)
        ee = self.ee_pos()
        # 宏步=40 物理步（0.16s）：执行率 κ≈0.88，想象按指令积分的步数误差 ~12%
        # （风险按步累积 → 可接受的标定误差，非结构性归零）。60 步 κ≈0.97 但
        # 转角全幅执行导致夹持滑落回升（14/20 vs 17/20），取折中。
        # 物体随动用 rigid_carry 协议：刚体夹持 Δobj≡Δee，想象同步平移。
        # 夹持期锁定顶视+指轴（DOWN+yaw_lock）：抓取瞬间姿态已对齐，纠偏量≈0
        # 不诱发滑落；纯位置 IK 会任由夹爪倾斜 → 指垫扫掠半径暴涨撞窄隙墙。
        self._goto([ee[0] + a[0], ee[1] + a[1], zt],
                   CLOSE_G if self.holding else OPEN_G, n_steps=40,
                   ik_iter=120 if self.holding else 60,
                   target_mat=DOWN, yaw_lock=self.holding)

        fail = self._collision_event()
        if fail:
            info["fail_reason"] = fail
            return StepResult(self.state(), -1.0, True, False, info)

        if self.holding:
            o = self._cube_pos()
            ee = self.ee_pos()
            if self.grasp_mode == "friction" and (
                    np.linalg.norm(o[:2] - ee[:2]) > 0.05
                    or (ee[2] - o[2]) > 0.06
                    or (o[2] < REST_Z + 0.005 and ee[2] > REST_Z + 0.04)):
                self.holding = False
                info["fail_reason"] = "grasp_failure"   # 滑落
                info["grasp_detail"] = "slip"
                return StepResult(self.state(), -1.0, True, False, info)
            if np.linalg.norm(o[:2] - np.asarray(self.task.goal)) < self.GOAL_R:
                info["fail_reason"] = None
                return StepResult(self.state(), 1.0, True, True, info)

        for (k, dx, dy) in self.kicks:
            if self.t == k:
                # 2D 瞬移量 → 物理一致踢击初速：v=sqrt(2*mu*g*d)，滑行距离≈d
                v = np.sign([dx, dy]) * np.sqrt(2 * 1.8 * 9.81 * np.abs([dx, dy]))
                self.data.qvel[self.cube_dadr:self.cube_dadr + 2] += v

        self.t += 1
        self.traj.append(self.state())
        self.obj_traj.append(self._cube_pos()[:2].copy())
        if self.t >= self.max_steps:
            info["fail_reason"] = "timeout"
            return StepResult(self.state(), -0.1, True, False, info)
        return StepResult(self.state(), 0.0, False, False, info)

    # ---------- 可视化 ----------
    def render(self, width=640, height=480, camera="cam_main"):
        renderer = mujoco.Renderer(self.model, height, width)
        renderer.update_scene(self.data, camera=camera)
        img = renderer.render()
        renderer.close()
        return img