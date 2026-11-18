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
   **收尾状态**（2026-09-28 用户决定，2026-11-16 更新）：
   a. ~~unfamiliar 经验 0.33 = 已知边界，已接受~~ **已被融合① belief-TTT 推后**：
      不改训练分布，测试时更新共享 belief 潜变量即把 unfamiliar 经验模式
      0.27→0.70 [0.52,0.83]（见「已完成：两项文献融合」）。根因重新定性为
      "测试时信念失配"而非容量问题；WM 密度特征+扩容降级为可选未来工作；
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

## 已完成：两项文献融合（2026-11-16，用户批准"那你融合吧"）

**融合① SCOUT 式 belief-TTT**（arXiv:2609.36107）：WM 权重冻结，FiLM belief
（dim=32）在预测坍缩（max pred<0.05）时沿几何可行探针路径采真实转移、200 步
Adam 在线更新后重规划；碰撞占比>0.25 的脏探针放弃。`run_belief.py`（n=30/格）：
unfamiliar frozen/evolve **0.27→0.70 [0.52,0.83]**、scratch 0.80→0.93 [0.79,0.98]；
familiar 四模式 0.83 且图模式零触发；4/6 unfamiliar 任务触发。
belief 梯度有限差分验证；剂量-反应定参 bd=32/200 步/lr=1e-2。

**融合② EmbodiedRSI 式 Beta/VOI 主动演化**（arXiv:2610.10498）：边级
Beta(1+succ,1+n−succ) 后验 + VOI/(代价) 排序，只探当前图路径上的决策相关边
（阈值 0.025，独立环境单段试执行）；成败都写回，n≥2 且成功率<0.45 的边被
查询排除；evolve 查询 k=3 惩罚迭代多路径。`run_evolve.py [--wall]`
（12 任务×3 seed 序贯流，两模式同开 belief 适应）：普通流图 10→70 边
（good 47）、墙流 6→28 边（good 27），探查 1/3 次；**成功率与步数两流均与
frozen 持平**（普通 0.50→0.67、墙 0.83→0.89）。诚实口径=验证性记忆增长成立、
演化成功率增益未证明；墙流残余失败=随机 grasp_failure，超出记忆机制作用域。
**归因洞见：旧 E3"演化增益"很大程度是 WM 坍缩伪影**（belief 修好选择后三模式收敛）。

**回归（融合代码下全部复跑）**：run_all 逐格与基线 4d2d9b7 逐位一致
（belief_dim=0 路径未动）；E3b 0.70 [0.52,0.83] 不变；smoke 全过；
旧 WM pickle（`_wm_wall_6_21.pkl`）兼容加载。
产物：`results/metrics_belief.json`、`metrics_evolve.json`、`metrics_evolve_wall.json`。
复现：`python run_belief.py` / `python run_evolve.py [--wall]`。
对应提交：**03d2b9e**（基线对照 4d2d9b7）。

## 已完成：E5 三轴测量（2026-11-16，用户要求"超越/更少点/更好轨迹"）

`run_quality.py`（E3/E3b 同协议同种子，成功率逐格互验一致；纯测量零行为改动，
smoke 全过）→ `results/metrics_quality.json`（含逐 episode 原始行+配对差值）：
- **A 轨迹质量=赢**：familiar 同 0.83 下配对（n=23 双成功对）路径长度
  **−0.118 [−0.189,−0.047]（−7.1% 显著）**、最小净空 **+0.0045 [+0.0019,+0.0071] 显著**；
  转角/步数不显著；代价=路点 +1.65。unfamiliar n=10 同向（仅佐证）。
- **B 点数="更少点"撤销**：E2b adaptive 15.36 点/ep vs sparse 5.83（成功率逐位不变）；
  存活主张=**同等点预算布点对**（E2：13.13≈dense 12.67，0.90 vs 0.57）
  + 扰动按需付费（+9.5 点买 +0.086 显著）。
- **C 时延=输，撤销**：familiar plan() scratch 111ms vs frozen 446ms（候选池全过 WM 打分）。
对应提交：**1139e13**。

## 已完成：MuJoCo 3D 真实接触验证层（2026-11-17）

`envs/grasp3d.py` + `envs/ik3d.py`：复用 2D Task/状态接口，路点→阻尼最小二乘 IK→
6-DOF 臂 EE，**真实接触摩擦抓取**（双指接触确认+居中/偏心即时 abort，非运动学吸附）。
`rigid_carry` 门控 + 共享旋钮默认关 → 2D 逐位不变（差 3.3e-16）。numpy WM 在 3D 转移
重训（hidden16+grasp 门+球内填充+门控行重采样），校准门 **MAE 0.108、argmax 3/4**。
- **E2b-3D 踢扰动配对（n=160/组，McNemar）=显著阳性**：自适应 0.581 vs 固定 0.512，
  独赢 12:1，**p=0.0034** → 核心在线重规划主张真实物理验证（可发表 3D 赢点）。
- **E3b-3D 密封墙=诚实阴性**：frozen/evolve 暂 0（2D 救 70%）；技能图模板 2–5 航点
  精度不足穿 3D 窄隙，缺口物理可穿已验证（正穿 4/4）。模板/路径精度开放问题。
- 两处真实物理修复：抓取腕部 yaw 自由→eccentric（加 yaw_lock 对齐物体面）；
  搬运纯位置 IK 倾斜扫掠撞墙（锁顶视+指轴）。obs 12/12、墙训练 12/12。
- 复现：`run_3d_train.py`（~30min）→`run_e2b_3d.py --n-seeds 40`/`run_e3b_3d.py`/
  `run_3d_smoke.py --mode friction`。结果 `results/metrics_{wm3d,e2b_3d,e3b_3d}.json`。
对应提交：**1c93a65**。

## 已完成：AWE 官方外部基线对比（2026-11-18，发表层级达标）

`adaptive_grasp/baselines/awe.py`：逐字移植 AWE（Shi et al. CoRL 2023,
arXiv:2307.14326）`dp_waypoint_selection`/`greedy` 的 pos_only 纯 numpy 路径
（剥离 wandb/robosuite/quat/env，对原版 8 trial×3 阈值 0 误差校验）。
`run_awe_3d.py`：E-AWE-3D 配对协议（同 seed 同 kicks，AWE 开环静态 vs 我们在线），
n=160/组（4 任务×40 seed），tau=0.01 dp：
- **adaptive 0.581 [0.504,0.655] vs AWE-static 0.506 [0.430,0.583]**，
  McNemar 独赢 **14:2，p=0.0042 显著**，净增益 +0.075；路点 7.0 vs 5.0。
- 意义：发表层级要求的 **≥1 已发表外部基线**，且在 MuJoCo 真实接触物理下赢，
  非 2D 自证。AWE 本质=离线静态路点提取（无在线适应），我们=在线风险门控重规划。
- 复现：`PYTHONPATH=. python run_awe_3d.py --n-seeds 40 --tau 0.01`（~95s）。
  结果 `results/metrics_awe_3d.json`。对应提交：**3c4d759**。

## 下一步（按序）

1. 可选（未来工作）：E3b-3D 技能图模板精度（richer 模板/在线穿隙精修），把 2D 的
   70% 密封墙救活迁移到 3D；
2. 可选（未来工作级，已被融合①部分取代）：WM 密度条件特征（+障碍数/平均净空、
   扩容重训，E3b pickle 需重做）——belief-TTT 已把 unfamiliar 边界推到 0.70，
   此项只剩"能否再进一步"的加分意义；
3. **可以开写论文**（2D 全清零 + 3D 核心验证 + 已发表外部基线显著超越已就绪）。主体素材：E3b 判决实验
   （0 vs 0.70）+ E3 三轮"归因→修复→复跑"闭环（0.27→0.83、0.53→0.83、0.77→0.97）
   + E2b 显著恢复增益（+0.086，McNemar p<1e-4）+ E2 门控避盲
   + E1/E4 预测验证有效性（含执行器口径的保守性与可校准性）
   + **融合① belief-TTT（unfamiliar 经验 0.27→0.70，零训练分布改动，familiar 零触发）**
   + **融合② Beta/VOI（验证性记忆增长 10→70 / 6→28 边 + 失败剪枝；成功率持平的
   诚实负结果 + "旧演化增益系 WM 坍缩伪影"归因洞见）**
   + **E5 轨迹质量（同成功率下路径短 7.1% + 净空更大，配对 CI 显著）**
   + **E2 同等点预算布点优越（13.13≈12.67 点，0.90 vs 0.57）**
   + **MuJoCo 3D 真实接触 E2b 显著阳性（0.581 vs 0.512，p=0.0034，12:1）+ 校准门 MAE 0.108**
   + **AWE 已发表外部基线显著超越（3D 真实接触，0.581 vs 0.506，p=0.0042，14:2，3c4d759）**；
   边界刻画：belief 适应依赖几何可行探针（墙场景靠质量门兜底）；演化不主张成功率增益；
   E3b-3D 密封墙迁移诚实阴性（模板精度开放问题）。
   已定搁置项：不引入 Jev（商业黑盒，仅 related work 可提 System One/Two 叙事）。

## 关键命令与环境

```bash
cd /d/自学习适应抓取算法
python -m adaptive_grasp.experiments.run_all          # 全套实验 ~90s
python -m adaptive_grasp.experiments.e2b_disturbance  # 扰动判决实验
python run_e3b.py                                     # E3b 密封墙（需 results/_wm_wall_6_21.pkl）
python run_belief.py                                  # 融合① belief-TTT 验证（~150s）
python run_evolve.py                                  # 融合② 序贯流演化（普通流）
python run_evolve.py --wall                           # 融合② 密封墙流
python run_quality.py                                 # E5 轨迹质量+配对+时延（~5min）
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
