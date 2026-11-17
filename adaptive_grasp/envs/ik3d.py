# -*- coding: utf-8 -*-
"""阻尼最小二乘 IK（6 自由度沙箱臂，自包含版）。"""
from __future__ import annotations

import numpy as np

import mujoco

ARM_JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")
DOWN = np.diag([1.0, -1.0, -1.0])   # 夹爪局部 +z 朝下：桌面顶抓姿态


def _ee_pose(model, data):
    sid = model.site("ee").id
    return np.array(data.site_xpos[sid]), np.array(data.site_xmat[sid]).reshape(3, 3)


def _rot_err(R, target_mat, yaw_lock=False):
    # 只约束接近轴（夹爪局部 +z → 目标 z 列），绕轴 yaw 自由：
    # 平行夹爪抓方块时 yaw 180° 只是两指互换，物理等价。
    # 误差 = 0.15 * cross(z_cur, z_tgt)：幅值 sin(ang)，方向即旋转轴。
    # 旧版 min(ang,0.5) 限幅在 ang>0.5 后梯度为零 → 180° 翻转分支永远纠不回
    # （指垫朝天、水平扫掠 62mm，净空充足仍撞柱的根因）；叉积形式处处有梯度，
    # 180° 鞍点用确定性微扰打破。降权 0.15 防姿态压过毫米级位置误差。
    z_cur, z_tgt = R[:, 2], target_mat[:, 2]
    v = np.cross(z_cur, z_tgt)
    if np.linalg.norm(v) < 1e-9 and z_cur @ z_tgt < 0:
        helper = np.array([1.0, 0.0, 0.0]) if abs(z_cur[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        v = np.cross(z_cur, helper) * 1e-3
    e = 0.15 * v
    if yaw_lock:
        # 抓取期锁定指轴（局部 x）平行于物体面：轴对齐方块的面在 ±X/±Y，
        # 任意 yaw（如 58°）闭合会挤角弹出（eccentric）。±X 物理等价（两指互换），
        # 取与当前 x 同向的目标打破 180° 鞍点。顶视下 x 水平 → cross 纯竖直=yaw。
        x_cur = R[:, 0].copy()
        x_tgt = target_mat[:, 0].copy()
        if x_cur @ x_tgt < 0:
            x_tgt = -x_tgt
        e = e + 0.15 * np.cross(x_cur, x_tgt)
    return e


def pose_ik(model, data, target_pos, target_mat=DOWN, max_iter=60,
            tol=2e-4, damp=1e-3, yaw_lock=False):
    """从当前构型暖启动求解关节角；调用后 data.qpos 恢复原值。

    target_mat=None → 纯位置 IK（抓取居中/下降期用：姿态修正会移动 ee xy，
    与毫米级居中互相追逐）；自由运动期用 DOWN 顶视约束防夹爪倾斜扫掠。
    yaw_lock=True → 额外锁定指轴平行物体面（抓取期防偏心挤角）。
    """
    jids = [model.joint(n).id for n in ARM_JOINTS]
    q0 = data.qpos[jids].copy()
    q = q0.copy()

    def forward(q_):
        data.qpos[jids] = q_
        mujoco.mj_forward(model, data)
        return _ee_pose(model, data)

    def err_vec(p, R):
        if target_mat is None:
            return target_pos - p
        return np.concatenate([target_pos - p, _rot_err(R, target_mat, yaw_lock)])

    best, best_err = q.copy(), np.inf
    for _ in range(max_iter):
        p, R = forward(q)
        e_pos = target_pos - p
        e_rot = np.zeros(3) if target_mat is None else _rot_err(R, target_mat, yaw_lock)
        e = np.concatenate([e_pos, e_rot]) if target_mat is not None else e_pos
        err = float(np.linalg.norm(e))
        if err < best_err:
            best_err, best = err, q.copy()
        # 位置/姿态分别判敛：降权姿态误差若混入合成范数，会被毫米级位置 tol
        # 掩盖 → 带 90° 倾斜提前终止（翻转载荷下指垫水平扫掠撞柱）。
        if np.linalg.norm(e_pos) < tol and np.linalg.norm(e_rot) < 0.015:
            break
        J = np.zeros((len(e), 6))
        h = 1e-6
        for j in range(6):
            qp = q.copy()
            qp[j] += h
            p2, R2 = forward(qp)
            J[:, j] = (e - err_vec(p2, R2)) / h
        dq = J.T @ np.linalg.solve(J @ J.T + damp * np.eye(len(e)), e)
        q = np.clip(q + dq, model.jnt_range[jids][:, 0], model.jnt_range[jids][:, 1])
    data.qpos[jids] = q0
    mujoco.mj_forward(model, data)
    return best