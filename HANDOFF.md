# HANDOFF — 自学习适应抓取算法（新会话从这里开始）

## 项目是什么

`D:\自学习适应抓取算法` 是一套「抓取-搬运任务的自适应规划」算法验证系统
（纯 numpy，Python 3.10，依赖见 `requirements.txt`，已入 git）。
三层机制：①世界模型预测验证选路 ②风险门控自适应路标点（高风险加密/低风险稀疏）
③经验技能图（关系锚点抽象 → 新颖起终点再落地 → 演化写回）。
环境：`adaptive_grasp/envs/grasp2d.py`（接近→抓取→搬运两阶段，含遮挡抓取/碰撞/噪声）。
四个对照模式：scratch / fixed_bank / frozen_graph / evolve_graph（`agent.py`）。

## 已证实结论（当前代码复跑核对 2026-09-25，带 Wilson95，勿夸大勿缩小）

1. **E3b 密封墙判决（最强正结果）**：scratch 0.00、fixed_bank 0.00、
   技能图 0.70 [0.52,0.83]（n=30）——「现算」在窄缺口墙彻底失效，经验图靠
   缺口锚定再落地 + fine 边距(0.12)修复打通。复现：`python run_e3b.py`。
2. **E2**：adaptive 0.90 ≈ fixed_sparse 0.87（配对样本，未做配对检验）
   > fixed_dense 0.57。只主张「门控避开盲目加密的失败模式」；
   **密度经济主张已撤销**（adaptive 路点 13.13 ≥ dense 12.67）。
3. **E1**：WM pairwise 排序 0.70，校准 MAE 0.38→0.30，选中候选拿到 oracle 的 224/232。
4. **E3 常规场景为负结果（已归因，见下）**：graph 0.27/0.33 << scratch 0.83/0.93。
   旧文档「技能图 0.57-0.60 > 固定骨架」**不可复现，已撤销**（旧 run 无版本存档，
   git 基线 b0aff74 起才可控）。
5. **演化机制未生效**：evolve≡frozen 逐格相同，图写回零增长（9→9、6→6）。
6. E2b 扰动恢复无显著优势（0.82 vs 0.83，n=60；影子区 +0.05 n.s.，待 n=250）。

## 当前活跃任务：修 E3 两个确诊缺陷 → 复跑

`trace_e3_graph.py`（python trace_e3_graph.py，~4min）归因结论：

1. **编译丢抓取结构**：训练轨迹采样+DP 后锚点序列退化为 S→G 直连边（无落点在
   物体邻域 d<0.16 内），`graph.query` 返回不经过物体的 [start,goal] 路径，
   真实执行 0/30 全 executor_timeout。修：compile/采样必须保证 O 锚点存在。
2. **selector `-2.0×blocked` 加性硬门槛推翻 WM 正确判断**：WM 给必死图候选
   pred=0.000（正确），但干净必死（score≈-0.35）压过 1 段贴障的正确候选（≈-2.35）。
   修：blocked 改乘性门（或先过滤再按 pred 排）+ 图候选补"必经物体"校验。
3. 小 bug：`query` 候选名 `graph:S>S` 实为单条 S→G 边（names 只记边 u）。

## 下一步（按序）

1. 修上面 ①② → `python -m tests.test_smoke` → 复跑 `trace_e3_graph.py` 与
   `python -m adaptive_grasp.experiments.run_all`，检验 graph ≥ scratch；
   同时确认 E3b 修复过程没有回归（`python run_e3b.py` 应仍 0.70+）；
2. 演化写回零增长独立立项（锚点粒度 vs 新结构发现），否则"自进化"不能作为主张；
3. E2b n=250 定论：`adaptive_grasp/experiments/e2b_disturbance.py` 改 n_seeds；
   评估改配对检验（McNemar），替代独立 CI 对比；
4. 已知方法学欠账：E1 的"真实成功率"用 follow_path 测而最终执行用
   AdaptiveExecutor——补一条 WM-rollout vs 真实执行的一致性验证；
5. 可选：SandboxAdapter 对接 `D:\Arvix` MuJoCo 沙箱（venv：`D:\Arvix\.venv\Scripts\python.exe`，
   mujoco 3.12 + torch 2.13；M2 的 `run_episode`/`_goto`/`heights_from_rest` 可复用）；
6. 全部落定后写论文（用户已定：不投 arXiv，只完成论文；框架 = 机制设计 + 可证伪评估）。
   主体素材建议：E3b 判决实验（0 vs 0.70）+ E2 门控避盲 + E1 排序有效性；
   负结果 = E3 常规场景与演化零增长（修复成功则转正）+ E2b 扰动恢复边界。

## 关键命令与环境

```bash
cd /d/自学习适应抓取算法
python -m adaptive_grasp.experiments.run_all          # 全套实验 ~90s
python -m adaptive_grasp.experiments.e2b_disturbance  # 扰动判决实验
python run_e3b.py                                     # E3b 密封墙（需 results/_wm_wall_6_21.pkl）
python trace_e3_graph.py                              # E3 归因 trace（重训 WM，~4min）
python -m tests.test_smoke                            # 冒烟（须全过）
```
Python 3.10.11 + numpy 1.26.4 + matplotlib 3.10.9（requirements.txt）。
git 仓库已建：基线 b0aff74（改动前后都有历史可查）。论文素材在 `results/`。
`README.md` 是权威状态记录（含攻关史与文献对齐），本文件只记活跃任务与下一步。

## 纪律

- 每个结论必须带 CI 与复现命令，且**注明对应 git commit**（结果文件与代码状态必须可互验）；
- 改动前先 trace（blocked 段数、排序、执行结果三个数），改完必跑 `test_smoke`；
- 重跑结果覆盖 `results/*.json` 前先确认旧数字没有被文档引用（本次文档对齐的教训）；
- 用户已确认：实验做完再写论文，写作要求可随时问用户。
