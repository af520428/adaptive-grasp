# HANDOFF — 自学习适应抓取算法（新会话从这里开始）

## 项目是什么

`D:\自学习适应抓取算法` 是一套「抓取-搬运任务的自适应规划」算法验证系统
（纯 numpy，Python 3.10，依赖见 `requirements.txt`，已入 git）。
三层机制：①世界模型预测验证选路 ②风险门控自适应路标点（高风险加密/低风险稀疏）
③经验技能图（关系锚点抽象 → 新颖起终点再落地 → 演化写回）。
环境：`adaptive_grasp/envs/grasp2d.py`（接近→抓取→搬运两阶段，含遮挡抓取/碰撞/噪声）。
四个对照模式：scratch / fixed_bank / frozen_graph / evolve_graph（`agent.py`）。

## 已证实结论（2026-09-28 E3 修复后复跑，带 Wilson95，勿夸大勿缩小）

1. **E3b 密封墙判决（最强正结果，修复后无回归）**：scratch 0.00、fixed_bank 0.00、
   技能图 frozen/evolve 0.70 [0.52,0.83]（n=30）。复现：`python run_e3b.py`。
2. **E3 常规场景（三轮修复后）**：familiar **四模式全 0.83**（evolve 已追平，
   对照 trace 30 episode 零分歧）；unfamiliar **scratch 0.97**（选择器重设计后
   反超旧基线 0.93）、经验三模式 0.33。
   归因→修复闭环已完成三轮（旧 0.27=编译退化+门控反噬；evolve 0.53=写回膨胀出
   S→G 捷径边被距离 Dijkstra 选中；scratch-unfamiliar 0.77 回升 0.97=坍缩检测
   几何安全回退，见 README「E3 归因与修复」）；
   **收尾状态**（2026-09-28 用户决定）：
   a. **unfamiliar 经验 0.33 = 已知边界，已接受**：根因=WM 无密度条件特征，
      3 障碍环境下对全体候选预测坍缩≈0（trace_unfamiliar 实锤）；朴素扩训练
      分布已试并回退（毒化全局危险先验，E3→0.00、E1→0.48）。升级世界模型
      （密度特征+扩容）为可选未来工作；论文写入"适用条件"章节，与 E3b 墙上
      0.70（WM 保留区分度）构成对照；
   b. **零预测门已重设计**：max pred < 0.05 判定 WM 无区分度 → 回退
      "blk=0 优先 + 最小净空裕度 + 代价"几何安全排序；有判断力时悬崖保留。
      familiar 0.83 与 E3b 0.70 无回归。
3. **E2**：adaptive 0.90 ≈ fixed_sparse 0.87（配对未检验）> fixed_dense 0.57；
   只主张门控避盲，密度经济主张已撤销（13.13 vs 12.67）。
4. **E1**：pairwise 0.70，MAE 0.38→0.30，oracle 差距 224/232。
5. **E2b 扰动恢复已定论转正（2026-09-28）**：配对 1500/组，adaptive 0.846 vs
   fixed 0.760，McNemar p<1e-4 显著（+0.086）。复现：
   `python -m adaptive_grasp.experiments.e2b_disturbance`。

## 已完成：E3 核心缺陷修复（2026-09-28）

① `compile` 物体锚点保护（缺 d<0.16 邻域点时按最近轨迹点方向插入 0.12 偏移 O 锚点）；
② `selector` 结构门（必经物体）+ 零预测门（pred≤0.02 且场上有 pred>0.02 者垫底）；
③ `query` 命名修复。效果：familiar frozen 0.27→0.83=scratch，图候选实测 11/15，
E3b 0.70 无回归。三处修复的动机数据都写在 README「E3 归因与修复」。

## 已完成：evolve 回归修复（2026-09-28 第二轮）

预想的"写回覆盖干净模式"被 trace 证伪（零模式覆盖）；真实根因=写回膨胀
（10→41 边）后 S→G 捷径边被距离 Dijkstra 选中→候选被结构门拦→选择权落到
必败 bank 重写候选。修复=`query` 的 Dijkstra 带抓取阶段约束（状态=(锚点,阶段)，
途经 O_* 翻转，终点取 (G,1)）。结果：evolve 0.53→0.83，familiar 四模式全 0.83，
对照 trace 零分歧；E3b 0.70 无回归；smoke 已加"图候选必经物体"不变量。

## 已完成：选择器坍缩回退重设计（2026-09-28 第三轮）

零预测门绝对阈值悬崖（会放大全零噪声）换成**坍缩检测+几何安全回退**：
max pred < 0.05 → WM 无区分度，改按"blk=0 优先 → 最小净空裕度大者优先 → 代价小者优先"
排序；WM 有判断力时悬崖保留。结果：scratch-unfamiliar **0.77→0.97**（反超旧基线 0.93），
familiar 四模式 0.83、E2、E1、E3b 0.70 全部无回归。unfamiliar 经验 0.33 按用户决定
**接受为已知边界**（WM 密度不可条件化；升级 WM 列为未来工作）。

## 已完成：E2b n=250 定论（2026-09-28）

配对设计（同 seed 同 kicks）+ 精确 McNemar：adaptive 0.846 vs fixed 0.760，
独赢 215:86，p<1e-4，**显著 +0.086**——机制主张②首次拿到显著正结果；
与 E2 静态场景"无差异"互补成"风险门控：静态省、扰动赢"的完整叙事。
结果文件 `results/metrics_e2b.json`。

## 已完成：E4 一致性验证（2026-09-29，方法学欠账清零）

`experiments/e4_consistency.py`：36 候选 × AdaptiveExecutor MC15 为 ground truth。
发现：①WM 想象推演**系统性悲观**（pred≈0.01→真实 0.34），机理=推演不模拟执行器
插点/重规划自救；②序信息保留（Spearman 0.57，pairwise 0.59，弱于 follow_path 口径
的 0.70）；③执行器口径 Platt 重校准 MAE 0.40→0.28（a=0.32 拉伸，"压缩但单调"）；
④选中候选 0.844 vs oracle 0.922。论文口径改写：E1 的"预测验证有效"需限定为
**"排序方向正确但幅值保守，需按执行器口径校准"**。产物：
`results/metrics_e4.json`、`fig_e4_consistency.png`。

## 下一步（按序）

1. 可选：SandboxAdapter 对接 `D:\Arvix` MuJoCo 沙箱（venv：`D:\Arvix\.venv\Scripts\python.exe`，
   mujoco 3.12 + torch 2.13；M2 的 `run_episode`/`_goto`/`heights_from_rest` 可复用）；
2. 可选（未来工作级）：WM 密度条件特征（+障碍数/平均净空、扩容重训，E3b pickle 需重做）
   ——若做成，unfamiliar 经验 0.33 的边界可能被推后，论文加分项；
3. **全部 2D 层任务已清零 → 可以开写论文**。主体素材：E3b 判决实验
   （0 vs 0.70）+ E3 三轮"归因→修复→复跑"闭环（0.27→0.83、0.53→0.83、0.77→0.97）
   + E2b 显著恢复增益（+0.086，McNemar p<1e-4）+ E2 门控避盲
   + E1/E4 预测验证有效性（含执行器口径的保守性与可校准性）；
   边界刻画：unfamiliar 经验 0.33（WM 坍缩机制，含朴素扩分布负结果）。
   已定搁置项：不引入 Jev（商业黑盒，仅 related work 可提 System One/Two 叙事）。

## 关键命令与环境

```bash
cd /d/自学习适应抓取算法
python -m adaptive_grasp.experiments.run_all          # 全套实验 ~90s
python -m adaptive_grasp.experiments.e2b_disturbance  # 扰动判决实验
python run_e3b.py                                     # E3b 密封墙（需 results/_wm_wall_6_21.pkl）
python trace_e3_graph.py                              # E3 归因 trace（重训 WM，~4min）
python trace_evolve.py                                # evolve vs frozen 写回对照 trace
python trace_unfamiliar.py                            # unfamiliar WM 坍缩归因 trace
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
