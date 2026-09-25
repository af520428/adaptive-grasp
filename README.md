# 自学习适应抓取算法 — 仿真验证系统

用「局部世界模型预测验证 + 风险门控自适应插点 + 经验技能图演化」做抓取-搬运算法验证的工程系统。参考路线：AWE（路标点稀疏化）+ τ₀-WM / Robot-Factored WM（动作条件世界模型评估）+ Foresight（世界模型风险监测与保形校准）。

## 快速开始

```bash
pip install -r requirements.txt     # numpy==1.26.4 matplotlib==3.10.9（Python 3.10）
python -m adaptive_grasp.experiments.run_all        # 完整实验（~90s）
python -m adaptive_grasp.experiments.run_all --quick # 快速档
python -m tests.test_smoke                             # 冒烟测试（~30s，注意须用 -m）
python run_e3b.py                                    # E3b 密封墙判决（需 results/_wm_wall_6_21.pkl）
python trace_e3_graph.py                             # E3 graph<scratch 归因 trace
```

结果输出到 `results/`：`report.md`（含 Wilson 95% CI）、`metrics.json`、`metrics_e3b.json`、3 张图。

## 系统结构

```
adaptive_grasp/
├── envs/          grasp2d.py 两阶段抓取-搬运环境 | layouts.py 训练/新颖/陌生布局
├── models/        mlp.py | world_model.py 集成世界模型（指令运动已知，只学物体动力学+事件概率）
├── planning/      candidates.py 两阶段候选生成+几何修复 | selector.py 预测验证选路
├── exec/          executor.py 风险门控自适应插点（加密/剪枝/局部重规划）
├── memory/        skill_graph.py 关系锚点技能图（编译/再落地/变异/写回）
├── agent.py       四模式总控：scratch | fixed_bank | frozen_graph | evolve_graph
└── experiments/   run_all.py E1 选择质量 / E2 自适应插点 / E3 经验迁移
```

## 核心机制

1. **预测验证选路**：候选路径（A* 直连 × 障碍左右翼 × 图查询结构）由世界模型想象推演打分：`success = P(抓取)·Π(1-危险)·P(到达)`，段风险=失败率+集成分歧。
2. **自适应插点**：段风险高 → 插 1/3、2/3 细分点（世界模型验证插点不降才生效，接近物体的最后一段禁止插点以保抓取方向）；低风险 → AWE 式剪枝；偏差连续超阈 → 局部重规划。
3. **经验技能图**（核心增量）：轨迹编译成关系锚点（物体邻域方位桶 / 弦坐标路点 / 净空桶，跨任务稳定）→ 新颖起终点再落地 + 成功率加权 Dijkstra → 执行成功后写回（只固化成功经验，重复失败的边被规划门控排除）。

## 当前实验结论（2026-09-25 用当前代码复跑核对，n=30/格，Wilson95）

> 本节数字与 `results/report.md`、`results/metrics_e3b.json`（当前代码复跑）一致。
> 旧版文档引用的「技能图 0.57–0.60 优于固定骨架」「自适应路点数约为稠密一半」
> 均**不可复现，已撤销**（旧 run 代码状态未存档，git 基线 `b0aff74` 起有版本记录）。

- **E3 常规场景：技能图当前全面落后**：novel_familiar scratch 0.83 [0.66,0.93] >
  fixed_bank 0.43 [0.27,0.61] > frozen/evolve_graph 0.27 [0.14,0.44]；
  novel_unfamiliar 0.93 / 0.50 / 0.33。**归因已确诊**（`trace_e3_graph.py`，见下文
  「E3 归因」）——是编译退化 + 门控设计缺陷，不是经验机制本身无效。
- **E2 自适应插点**：adaptive 0.90 [0.74,0.96] ≈ fixed_sparse 0.87 [0.70,0.95]
  （同种子配对样本，未做配对检验）> fixed_dense 0.57 [0.39,0.73]。
  站得住的主张是「风险门控避开了盲目加密的失败模式」；**密度经济主张撤销**
  （adaptive 平均路点 13.13 ≥ dense 12.67，插点 6.53/任务，省密度需优化插点策略）。
- **E1 选择质量**：pairwise 排序正确率 0.70；Platt 校准 MAE 0.38→0.30（偏保守）；
  选中候选拿到 oracle 可得 MC 成功 224/232——排序有效、概率偏保守。
- **E3b 密封墙（见下节）：经验图 0.70 vs scratch/fixed_bank 0.00 —— 目前对经验机制最有利的判决性证据。**
- **E2b 扰动恢复**：仍无显著优势（0.82 vs 0.83，n=60；影子区版 +0.05 不显著，待 n=250）。

## E3b 硬场景判决实验（密封墙 + 窄缺口，`envs/hard_layouts.py`）——已突破

墙由圆链密封整个边界，仅留 0.28 宽缺口（真实可通过、A* 粗膨胀栅格不可通过），
缺口位置训练/测试独立随机。**2026-09-25 当前代码复跑确认**（`python run_e3b.py`，n=30）：

| 模式 | scratch | fixed_bank | frozen_graph | evolve_graph |
|---|---|---|---|---|
| 成功率 | **0.00** | **0.00** | **0.70 [0.52,0.83]** | **0.70 [0.52,0.83]** |

「现算」在此类场景彻底失效（0/30），经验图靠**缺口锚定再落地 + fine 边距修复**
（膨胀 0.12 < 缺口半宽 0.14，见 `candidates.py:220`）找到了可行路线——
这是经验机制价值最有利的判决性证据。
注意：evolve 与 frozen 完全相同、图零增长（6 边），**演化机制仍未起作用**。

攻关历史（2026-09-06，留档）：曾长期四模式 0.00；先后修复布局无解题（缺口入工作区）、
预剪枝不可达点、重写循环自振荡等 7 个 bug，最终按 Lightning 原则
（Berenson & Abbeel：检索 → 底层规划器修复 → 复用，不做手工段级改写）
把手工重写整体替换为 fine 模式 `repair_waypoints` 后打通。
相关文献线：Thunder / SPARS（经验图随新任务生长）；窄通道 = 细边距 / bridge test /
路径库引导采样（arXiv:2510.12962）。

## E3 常规场景归因（`trace_e3_graph.py` 确诊，2026-09-25）

graph 0.27 << scratch 0.83 不是"经验机制无效"，是两个具体缺陷：

1. **编译丢抓取结构**：训练轨迹经执行采样 + DP 简化后，锚点序列退化为 S→G 直连边
   （无落点在物体邻域 d<0.16 内），`query` 返回 2 个路点、**根本不经过物体**的
   [start, goal] 路径 → 真实执行 0/30 全 `executor_timeout`。
2. **选择器硬门槛推翻 WM 正确判断**：WM 对这种必死路径预测 success=0.000（正确！），
   但 `-2.0×blocked` 加分门槛使"干净但不可能"的图候选（score≈-0.35）压过仅 1 段
   贴障的正确候选（≈-2.35），6 个任务中 4 个选中死路。blocked 惩罚应为乘性门
   （pred×clean）且图候选需补"两阶段必经物体"校验。
3. 小 bug：候选名 `graph:S>S` 实为单条 S→G 边（`query` 回溯的 `names` 只记边 u）。
4. 演化写回仍把执行轨迹坍缩进已有锚点（图 9→9 / 6→6 零增长），独立于上述缺陷。

**修复优先级**：① compile 保证物体邻域锚点不被 DP/采样抹掉；
② selector 门控改乘性 + 任务结构校验；③ 复跑 E3 检验"图 ≥ scratch"是否成立。

## 两层仿真规划

- **2D 快速层**（本仓库）：纯 numpy，演化类实验可跑数千 episode。
- **MuJoCo 高保真层**：复用 `D:\Arvix\sandbox` 房间沙箱（6-DOF 臂 + cube/cylinder/ball，含 T2 抛物线顶点接球任务），其 M2 已有 S_direct/S_detour 骨架选择、风险门控执行和已训练世界模型（`sandbox/models/*.pt`）。待接入：`SandboxAdapter` 把技能图产出的路标点序列转成 EE 骨架（approach→grasp→lift→carry→place）执行，与 M2 固定骨架对比（运行环境：`D:\Arvix\.venv`，mujoco 3.12 + torch 2.13）。
