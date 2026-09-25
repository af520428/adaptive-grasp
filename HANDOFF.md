# HANDOFF — 自学习适应抓取算法（新会话从这里开始）

## 项目是什么

`D:\自学习适应抓取算法` 是一套「抓取-搬运任务的自适应规划」算法验证系统（纯 numpy，Python 3.10）。
三层机制：①世界模型预测验证选路 ②风险门控自适应路标点（高风险加密/低风险稀疏）③经验技能图
（关系锚点抽象 → 新颖起终点再落地 → 演化写回）。环境：`adaptive_grasp/envs/grasp2d.py`
（接近→抓取→搬运两阶段，含遮挡抓取/碰撞/噪声）。四个对照模式：scratch / fixed_bank /
frozen_graph / evolve_graph（`agent.py`）。

## 已证实结论（带 Wilson95 CI，勿夸大勿缩小）

1. 结构可改写 > 写死骨架：novel 场景 0.57-0.60 vs 0.33-0.43（陌生障碍组 CI 基本不重叠）；
2. WM 预测排序有效：pairwise 0.73，选中候选拿到 oracle 可得成功的大部分；
3. 风险门控省密度：0.87 成功率 = 固定稀疏，路标点 ~一半于固定稠密（0.73）。
负结果：扰动恢复暂无显著优势（+0.05 n.s.，待 n=250 定论）；密封墙极端场景四模式全 0.00。

## 当前活跃任务：密封墙（`envs/hard_layouts.py`）

墙 = 8 圆链密封边界，仅留 0.28 宽缺口（真实可通过：物体净空 0.04/侧；A* 粗栅格 0.15 膨胀不可通过）。
缺口位置训练/测试独立随机 → scratch 0.00（考题有效），经验机制必须自己证明价值。

**已修 7 个 bug（勿重复排查）**：物体碰撞线段端点、两阶段候选结构、避障膨胀按物体半径、
A* 补丁端点吸附、缺口入工作区（obj/goal 放低）、fine 边距 0.12（须 < 缺口半宽 0.14）、
retarget 物体重定凭据（相似变换不携带物体位置，最近点重定到 new.obj）。

**文献定位（已联网核查）**：Lightning（Berenson & Abbeel）= 检索→底层规划器修复→复用，
不做手工段级改写；价值 = 省规划代价 + 已验证通道统计，不是替代底层规划器可解性。
已据此把手工重写替换为 fine 模式 `repair_waypoints`（细膨胀 0.12 的 A* 补丁）。

**当前卡点**：E3b 仍四模式 0.00（n=30）。单个组件 trace 都对，但修复后**整条
agent.plan 管线没端到端 trace 过**。三个候选原因：fine 补丁候选仍不干净 / 排序没选中它
（全零平票时 -2.0*blocked 硬门槛是否生效）/ 0.04 净空缺口的物理通过失败。

## 下一步（按序）

1. **端到端 trace**（test[0]，一次分辨三原因）：构建 bank → `agent.plan(test_task)` 打印
   ranked 全列表与 chosen → 对最干净重写候选 `AdaptiveExecutor.execute` 直接执行看物理结果；
2. 按诊断修复 → 跑 `e3_transfer(wm, wall_train_layouts(6,21), wall_test_layouts(6,33), [], n_seeds=5)`；
3. E2b n=250：`python -m adaptive_grasp.experiments.e2b_disturbance`（改 n_seeds），定论 +0.05 信号；
4. 可选：SandboxAdapter 对接 `D:\Arvix` MuJoCo 沙箱（venv：`D:\Arvix\.venv\Scripts\python.exe`，
   mujoco 3.12 + torch 2.13；M2 的 `run_episode`/`_goto`/`heights_from_rest` 可复用）；
5. 全部落定后写论文（用户已定：不投 arXiv，只完成论文；框架 = 机制设计 + 可证伪评估，
   三条正结论为主体，负结果为适用边界刻画，密封墙作附带贡献）。

## 关键命令与环境

```bash
cd /d/自学习适应抓取算法
python -m adaptive_grasp.experiments.run_all          # 全套实验 ~90s
python -m adaptive_grasp.experiments.e2b_disturbance  # 扰动判决实验
python -m tests.test_smoke                            # 冒烟（须全过）
python -m adaptive_grasp.experiments.run_all --quick  # 快速档
```
依赖：numpy + matplotlib（系统 python 3.10 已装）。论文素材在 `results/`（report.md、
metrics.json、fig_*.png）。`README.md` 是权威状态记录（含全部 bug 修复史与文献对齐）。

## 纪律

- 每个结论必须带 CI 与复现命令；不许把"未验证"写成"已验证"；
- 改动前先 trace（blocked 段数、排序、执行结果三个数），改完必跑 `test_smoke`；
- 用户已确认：实验做完再写论文，写作要求可随时问用户。
