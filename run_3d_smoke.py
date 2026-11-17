# -*- coding: utf-8 -*-
"""3D 层冒烟：单 episode 脚本路点执行 + 关键帧渲染（摩擦抓取 vs weld 对照）。"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

from adaptive_grasp.envs.grasp2d import Task
from adaptive_grasp.envs.grasp3d import GEO3D, Grasp3DEnv, reachable

RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
GEO = GEO3D


def smoke_task(obstacles=()):
    return Task(start=(-0.30, -0.15), obj=(-0.10, 0.05), goal=(-0.25, 0.18),
                obstacles=list(obstacles), **GEO)


def follow(env, wp, grab=None, conds=(), tag=""):
    s = env.state()
    wp = [np.asarray(w, float) for w in wp]
    steps = 0
    res = None
    while steps < env.max_steps:
        if len(wp) > 1 and np.linalg.norm(s[:2] - wp[1]) < env.MAX_STEP * 0.25:
            wp = wp[1:]
            continue
        tgt = wp[1] if len(wp) > 1 else wp[-1]
        d = tgt - s[:2]
        n = np.linalg.norm(d)
        a = d / max(n, 1e-9) * min(n, env.MAX_STEP)
        res = env.step(a)
        s = res.obs
        steps += 1
        if grab is not None:
            for name, cond in conds:
                if cond(env, steps) and name not in grab.done:
                    grab.done.add(name)
                    grab.save(env, name)
        if res.done:
            break
    return res, steps


class FrameGrab:
    def __init__(self, outdir, tag):
        self.outdir, self.tag, self.done = outdir, tag, set()

    def save(self, env, name):
        from PIL import Image
        img = env.render(640, 480, camera="cam_work")
        Image.fromarray(img).save(os.path.join(self.outdir, f"mujoco_ep_{self.tag}_{name}.png"))
        print(f"    [frame] {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="friction", choices=["friction", "weld"])
    ap.add_argument("--obs", action="store_true", help="加一个障碍柱验证碰撞语义")
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    obs = [(-0.20, -0.06, 0.05)] if args.obs else []
    task = smoke_task(obs)
    for p in (task.start, task.obj, task.goal):
        assert reachable(p), f"unreachable {p}"
    env = Grasp3DEnv(task, seed=0, grasp_mode=args.mode)
    fg = FrameGrab(RESULTS, args.mode)
    conds = [
        ("approach", lambda e, t: t == 12),
        ("grasped", lambda e, t: e.holding and e.phase == "lift"),
        ("carry", lambda e, t: e.holding and e.phase == "carry"),
    ]
    t0 = time.time()
    res, steps = follow(env, [task.start, task.obj, task.goal], grab=fg, conds=conds,
                        tag=args.mode)
    fg.save(env, f"end_{int(res.success)}")
    print(f"[{args.mode}] success={res.success} steps={steps} "
          f"fail={res.info.get('fail_reason')} holding={env.holding} "
          f"({time.time()-t0:.1f}s)")
    print(f"    final cube={np.round(env._cube_pos(), 3)} goal={task.goal}")


if __name__ == "__main__":
    main()