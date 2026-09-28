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
2. **E3 常规场景（两轮修复后）**：familiar **四模式全 0.83**（evolve 已追平，
   对照 trace 30 episode 零分歧）；unfamiliar scratch 0.77、经验三模式 0.33。
   归因→修复闭环已完成两轮（旧 0.27=编译退化+门控反噬；evolve 0.53=写回膨胀出
   S→G 捷径边被距离 Dijkstra 选中，见 README「E3 归因与修复」）；
   **剩余问题状态**（2026-09-28 unfamiliar 归因后）：
   a. **unfamiliar 0.33——根因已定位**：WM 在 3 障碍环境对全体候选预测坍缩≈0
      （15 维最近障碍特征无法条件化密度），选择退化为掷骰子→经验候选撞墙
      （frozen 8/30 vs scratch 18/30，几乎全 gripper_collision）。
      **已尝试并回退的修法**：1~4 障碍布局混入 WM 训练——稠密碰撞样本抬高全局
      危险先验，熟悉场景也坍缩（E3 0.83→0.00，E1 pairwise 0.48），负结果留档于
      trace_unfamiliar.py 文档字符串。治本路线=密度条件特征+模型扩容/事件流均衡
      （较大工程），或暂时接受为已知边界（墙场景 WM 有区分度，故 E3b 不受影响）；
   b. **零预测门**：在全零坍缩环境放大噪声（trace_unfamiliar task1 实锤：0.023
      恰过阈值压死全零好路，scratch 也被拖 0/5；熟悉场景 scratch 0.93→0.77）。
      候选设计：相对 margin、按来源分域、或坍缩检测（max pred<ε 时回退纯几何
      净空排序）。
3. **E2**：adaptive 0.90 ≈ fixed_sparse 0.87（配对未检验）> fixed_dense 0.57；
   只主张门控避盲，密度经济主张已撤销（13.13 vs 12.67）。
4. **E1**：pairwise 0.70，MAE 0.38→0.30，oracle 差距 224/232。
5. E2b 扰动恢复无显著优势（0.82 vs 0.83，n=60；影子区 +0.05 n.s.，待 n=250）。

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

## 下一步（按序）

1. **零预测门重设计**（问题 b，改动小、先做）：坍缩检测——当场上 max pred < ε
   时视为 WM 无信息，回退"几何净空最大优先"排序、禁用 -50 悬崖；改后复跑
   trace_unfamiliar/run_all，验证 scratch-unfamiliar 回到 0.9x 且 familiar 不退；
2. **unfamiliar 决策点**（问题 a，二选一，问用户取向）：做 WM 密度条件特征
   （+障碍数/平均净空等维、扩容重训，E3b pickle 需重做）或接受 0.33 为已知边界
   写入论文适用条件章节；
2. E2b n=250 定论：`adaptive_grasp/experiments/e2b_disturbance.py` 改 n_seeds；
   评估改配对检验（McNemar），替代独立 CI 对比；
3. 方法学欠账：E1 的"真实成功率"用 follow_path 测而最终执行用 AdaptiveExecutor——
   补 WM-rollout vs 真实执行一致性验证；
4. 可选：SandboxAdapter 对接 `D:\Arvix` MuJoCo 沙箱（venv：`D:\Arvix\.venv\Scripts\python.exe`，
   mujoco 3.12 + torch 2.13；M2 的 `run_episode`/`_goto`/`heights_from_rest` 可复用）；
5. 全部落定后写论文（用户已定：不投 arXiv，只完成论文）。主体素材：E3b 判决实验
   （0 vs 0.70）+ E3 两轮"归因→修复→复跑"闭环（0.27→0.83、0.53→0.83）+ E2 门控避盲
   + E1 排序有效性；边界刻画：unfamiliar 0.33（经验何时该信）、零预测门误伤、
   E2b 扰动恢复不显著。
   已定搁置项：不引入 Jev（商业黑盒，仅 related work 可提 System One/Two 叙事）。

## 关键命令与环境

```bash
cd /d/自学习适应抓取算法
python -m adaptive_grasp.experiments.run_all          # 全套实验 ~90s
python -m adaptive_grasp.experiments.e2b_disturbance  # 扰动判决实验
python run_e3b.py                                     # E3b 密封墙（需 results/_wm_wall_6_21.pkl）
python trace_e3_graph.py                              # E3 归因 trace（重训 WM，~4min）
python trace_evolve.py                                # evolve vs frozen 写回对照 trace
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
