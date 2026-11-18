# -*- coding: utf-8 -*-
"""AWE 外部基线（Automatic Waypoint Extraction）核心算法——逐字移植 pos_only 路径。

来源：Shi, Sharma, Zhao, Finn. "Waypoint-Based Imitation Learning for Robotic
Manipulation." CoRL 2023. arXiv:2307.14326. https://lucys0.github.io/awe/
代码：D:\\Arvix\\awe-master\\awe-master\\waypoint_extraction\\
    {extract_waypoints.py, traj_reconstruction.py}（公开 API：dp_waypoint_selection,
    greedy_waypoint_selection）。

AWE 原模块顶层 import wandb / robosuite / mujoco-py（重依赖，pos_only 几何路径
并不需要）。本文件仅逐字保留 pos_only=True 分支用到的纯 numpy 计算
（linear_interpolation / point_line_distance / pos_only_geometric_waypoint_trajectory
/ total_traj_err / dp_waypoint_selection / greedy_waypoint_selection），
删除该分支不触及的 quat/gripper/env 重建代码与 wandb 日志；几何与 DP 逻辑与原文一致。
唯一改动：pos_only_geometric_waypoint_trajectory 内的 print 改为可选（避免 DP
O(N^2) 次调用刷屏），不影响任何数值。

AWE 是离线静态路点抽取：从示范轨迹求「几何重建误差<阈值的最少路点」，执行时
路点固定、无在线适应。本基线用其原版抽取，再开环执行，与我们的在线自适应对比。
"""
from __future__ import annotations

import copy

import numpy as np


def linear_interpolation(p1, p2, t):
    return p1 + t * (p2 - p1)


def point_line_distance(point, line_start, line_end):
    line_vector = line_end - line_start
    point_vector = point - line_start
    t = np.dot(point_vector, line_vector) / np.dot(line_vector, line_vector)
    t = np.clip(t, 0, 1)
    projection = linear_interpolation(line_start, line_end, t)
    return np.linalg.norm(point - projection)


def total_traj_err(err_list):
    return np.max(err_list)


def pos_only_geometric_waypoint_trajectory(actions, gt_states, waypoints,
                                           return_list=False, verbose=False):
    if waypoints[0] != 0:
        waypoints = [0] + waypoints
    keypoints_pos = [actions[k] for k in waypoints]
    state_err = []
    n_segments = len(waypoints) - 1
    for i in range(n_segments):
        start_keypoint_pos = keypoints_pos[i]
        end_keypoint_pos = keypoints_pos[i + 1]
        start_idx = waypoints[i]
        end_idx = waypoints[i + 1]
        segment_points_pos = gt_states[start_idx:end_idx]
        for i in range(len(segment_points_pos)):
            pos_err = point_line_distance(
                segment_points_pos[i], start_keypoint_pos, end_keypoint_pos)
            state_err.append(pos_err)
    if verbose and state_err:
        print(f"Average pos error: {np.mean(state_err):.6f} \t "
              f"Max pos error: {np.max(state_err):.6f}")
    if return_list:
        return total_traj_err(state_err), state_err
    return total_traj_err(state_err)


def greedy_waypoint_selection(actions=None, gt_states=None, err_threshold=None,
                              pos_only=True):
    """AWE greedy_waypoint_selection 的 pos_only 分支（逐字）。"""
    waypoints = [len(actions) - 1]
    for i in range(len(actions)):
        total_traj_err_, reconstruction_error = pos_only_geometric_waypoint_trajectory(
            actions=actions, gt_states=gt_states, waypoints=waypoints, return_list=True)
        if total_traj_err_ < err_threshold:
            break
        max_error_frame = np.argmax(reconstruction_error)
        while max_error_frame in waypoints:
            reconstruction_error[max_error_frame] = 0
            max_error_frame = np.argmax(reconstruction_error)
        waypoints.append(max_error_frame)
        waypoints.sort()
    return waypoints


def dp_waypoint_selection(actions=None, gt_states=None, err_threshold=None,
                          pos_only=True):
    """AWE dp_waypoint_selection 的 pos_only 分支（逐字）：最少路点使 max 误差<阈值。"""
    if actions is None:
        actions = copy.deepcopy(gt_states)
    elif gt_states is None:
        gt_states = copy.deepcopy(actions)
    num_frames = len(actions)
    initial_waypoints = [num_frames - 1]
    memo = {}
    for i in range(num_frames):
        memo[i] = (0, [])
    memo[1] = (1, [1])
    func = pos_only_geometric_waypoint_trajectory
    min_error = func(actions, gt_states, list(range(1, num_frames)))
    if err_threshold < min_error:
        return list(range(1, num_frames))
    for i in range(1, num_frames):
        min_waypoints_required = float("inf")
        best_waypoints = []
        for k in range(1, i):
            waypoints = [j - k for j in initial_waypoints if j >= k and j < i] + [i - k]
            total_traj_err_ = func(actions=actions[k:i + 1],
                                   gt_states=gt_states[k:i + 1], waypoints=waypoints)
            if total_traj_err_ < err_threshold:
                subproblem_waypoints_count, subproblem_waypoints = memo[k - 1]
                total_waypoints_count = 1 + subproblem_waypoints_count
                if total_waypoints_count < min_waypoints_required:
                    min_waypoints_required = total_waypoints_count
                    best_waypoints = subproblem_waypoints + [i]
        memo[i] = (min_waypoints_required, best_waypoints)
    min_waypoints_count, waypoints = memo[num_frames - 1]
    waypoints += initial_waypoints
    waypoints = list(set(waypoints))
    waypoints.sort()
    return waypoints


def extract_waypoints(states, err_threshold, method="dp"):
    """便捷接口：states (N,d) 位置轨迹 → 路点索引列表。method=dp|greedy。"""
    states = np.asarray(states, float)
    if method == "dp":
        return dp_waypoint_selection(actions=states, gt_states=states,
                                     err_threshold=err_threshold, pos_only=True)
    return greedy_waypoint_selection(actions=states, gt_states=states,
                                     err_threshold=err_threshold, pos_only=True)