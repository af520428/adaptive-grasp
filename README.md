# 自学习适应抓取算法 — 仿真验证系统

用「局部世界模型预测验证 + 风险门控自适应插点 + 经验技能图演化」做抓取-搬运算法验证的工程系统。参考路线：AWE（路标点稀疏化）+ τ₀-WM / Robot-Factored WM（动作条件世界模型评估）+ Foresight（世界模型风险监测与保形校准）。

## 快速开始

```bash
pip install -r requirements.txt     # numpy==1.26.4 matplotlib==3.10.9（Python 3.10）
python -m adaptive_grasp.experiments.run_all        # 完整实验（~90s）
python -m adaptive_grasp.experiments.run_all --quick # 快速档
python -m tests.test_smoke                             # 冒烟测试（~30s，注意须用 -m）
python run_e3b.py                                    # E3b 密封墙判决（需 results/_wm_wall_6_21.pkl）
python run_belief.py                                 # 融合① belief-TTT 验证（~150s）
python run_evolve.py                                 # 融合② 序贯流演化实验（普通流）
python run_evolve.py --wall                          # 融合② 密封墙流
python run_quality.py                                # E5 轨迹质量+配对检验+规划时延（~5min）
python trace_e3_graph.py                             # E3 graph<scratch 归因 trace
python trace_evolve.py                               # evolve vs frozen 写回对照 trace
```

结果输出到 `results/`：`report.md`（含 Wilson 95% CI）、`metrics.json`、`metrics_e3b.json`、
`metrics_belief.json`、`metrics_evolve.json`、`metrics_evolve_wall.json`、
`metrics_quality.json`、4 张图。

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
3. **经验技能图**（核心增量）：轨迹编译成关系锚点（物体邻域方位桶 / 弦坐标路点 / 净空桶，跨任务稳定）→ 新颖起终点再落地 + 带抓取阶段约束的成功率加权 Dijkstra（搜索状态=(锚点,未抓/已抓)，必经物体；evolve 模式取 k=3 惩罚迭代多路径）→ 执行后写回（2026-11-16 起成败都写：成功固化、失败边 n≥2 且成功率<0.45 被查询排除，形成选择压力）。
4. **belief 测试时适应**（融合①，SCOUT arXiv:2609.36107 式，opt-in `belief_adapt=True`）：WM 权重冻结，共享 FiLM belief 潜变量（dim=32）在检测到预测坍缩（max pred < 0.05）时，沿几何可行探针路径采真实转移、以动力学预测误差做 200 步 Adam 在线更新，然后重规划。探针数据质量门：夹爪碰撞事件占比 >0.25 则放弃适应。
5. **Beta 后验 + VOI 主动探查**（融合②，EmbodiedRSI arXiv:2610.10498 式，evolve 模式）：每条边维护 Beta(1+succ, 1+n−succ) 置信后验；按「方差减少 / 几何代价」对**当前图路径上的决策相关边**排序，超阈值（0.025）时在独立探针环境做单段试执行，把真实结果写回后验——演化由"被动记账"变为"主动验证"。

## 当前实验结论（2026-11-16 文献融合后复跑；基线格 n=30，Wilson95）

> 基线数字对应 4d2d9b7 后代码（compile 物体锚点保护 + selector 结构门 + 坍缩检测
> 几何安全回退 + query 阶段约束）的 `results/report.md`、`results/metrics_e3b.json`；
> 融合数字（commit 03d2b9e）见「2026-11-16 文献融合」节与 `results/metrics_belief.json`、
> `metrics_evolve*.json`。run_all / E3b 在融合代码下复跑**逐格无回归**。
> 历史撤销记录：旧版「技能图 0.57–0.60 优于固定骨架」「自适应省密度一半」不可复现，已撤销。

- **E3 常规场景（全部修复后）**：novel_familiar 四模式**全部 0.83**
  （scratch=fixed_bank=frozen_graph=evolve_graph）；
  novel_unfamiliar **scratch 0.97 [0.83,0.99]**（几何安全回退后反超旧基线 0.93）、
  经验三模式 0.33——此为**不开 belief 适应的基线口径**；2026-11-16 融合①
  （belief-TTT，opt-in）把 unfamiliar 经验模式提到 **0.70 [0.52,0.83]**，
  原"已知边界"被推后（根因=WM 预测坍缩，见「unfamiliar 归因」与融合节）。
  总口径：**技能图稳定追平从头规划（熟悉 0.83）；增益目前仅在 E3b（现算 0.00 的
  场景）成立，"经验普遍超越现算"尚未证明**。
- **E2 自适应插点**：adaptive 0.90 [0.74,0.96] ≈ fixed_sparse 0.87 [0.70,0.95]
  （同种子配对，未做配对检验）> fixed_dense 0.57 [0.39,0.73]。
  只主张「风险门控避开盲目加密的失败模式」；**密度经济主张撤销**（13.13 vs 12.67 路点）。
- **E1 选择质量**：pairwise 0.70；Platt 校准 MAE 0.38→0.30；oracle 差距 224/232。
- **E4 想象推演 vs 真实执行一致性（方法学贡献，`e4_consistency.py`）**：以
  AdaptiveExecutor 为 ground truth（36 候选×MC15），WM 预测**系统性悲观**
  （pred≈0.01 → 真实 0.34；因想象推演不模拟执行器自救），但**序信息保留**
  （Spearman 0.57、pairwise 0.59）；执行器口径下重拟合 Platt 使 MAE
  **0.40→0.28**（a=0.32, b=1.25 单调拉伸）——"保守但可校准"成立。
  选中候选真实均值 0.844 vs oracle 0.922。含义：E1 的 0.70 系 greedy 执行器口径，
  论文主张须写成"预测验证有效但依赖执行器，校准需按部署执行器重拟合"。
- **E3b 密封墙（两轮修复+选择器重设计后均无回归）**：scratch 0.00、fixed_bank 0.00、
  frozen/evolve **0.70 [0.52,0.83]**——仍是经验机制最强证据。
  坍缩回退在墙场景生效方式=缺口穿越是唯一 blk=0 路线，必选它，逻辑自洽。
- **E2b 扰动恢复（n=250 定论，2026-09-28 转正）**：配对 1500/组，影子区踢动下
  adaptive **0.846 [0.827,0.863]** vs fixed_sparse **0.760 [0.738,0.781]**，
  McNemar 精确检验 p<1e-4（独赢 215 vs 86）→ **自适应显著占优 +0.086**。
  与 E2（静态场景无差异）合成完整叙事：风险门控在静态省而无功、扰动下兑现恢复力。
  复现：`python -m adaptive_grasp.experiments.e2b_disturbance`（~10min，
  → `results/metrics_e2b.json`）。

## E3b 硬场景判决实验（密封墙 + 窄缺口，`envs/hard_layouts.py`）——已突破

墙由圆链密封整个边界，仅留 0.28 宽缺口（真实可通过、A* 粗膨胀栅格不可通过），
缺口位置训练/测试独立随机。**2026-09-25 当前代码复跑确认**（`python run_e3b.py`，n=30）：

| 模式 | scratch | fixed_bank | frozen_graph | evolve_graph |
|---|---|---|---|---|
| 成功率 | **0.00** | **0.00** | **0.70 [0.52,0.83]** | **0.70 [0.52,0.83]** |

「现算」在此类场景彻底失效（0/30），经验图靠**缺口锚定再落地 + fine 边距修复**
（膨胀 0.12 < 缺口半宽 0.14，见 `candidates.py:220`）找到了可行路线——
这是经验机制价值最有利的判决性证据。
注意（2026-11-16 更新）：此基线口径下 evolve≡frozen、图零增长（6 边）。
融合②（Beta/VOI + 成败都写回）在序贯墙流上使图 **6→28 边**（good 27/28）、
3 次决策相关探查，但成功率与步数仍与 frozen 持平（0.83→0.89 两半段）——
**验证性记忆增长成立，演化成功率增益未证明**，见融合节。

攻关历史（2026-09-06，留档）：曾长期四模式 0.00；先后修复布局无解题（缺口入工作区）、
预剪枝不可达点、重写循环自振荡等 7 个 bug，最终按 Lightning 原则
（Berenson & Abbeel：检索 → 底层规划器修复 → 复用，不做手工段级改写）
把手工重写整体替换为 fine 模式 `repair_waypoints` 后打通。
相关文献线：Thunder / SPARS（经验图随新任务生长）；窄通道 = 细边距 / bridge test /
路径库引导采样（arXiv:2510.12962）。

## E3 归因与修复（trace_e3_graph.py 确诊 → 2026-09-28 修复复跑）

graph 0.27 << scratch 0.83 曾确诊为三个实现缺陷，均已修复并验证：

1. **编译丢抓取结构**（已修）：训练轨迹采样+DP 后锚点退化为 S→G 直连边，候选不经过
   物体、0/30 全超时。修复：`SkillGraph.compile` 保证物体邻域（d<0.16）锚点存在，
   缺失时按最近轨迹点方向插入 0.12 偏移 O 锚点。
2. **选择器门槛推翻 WM 正确判断**（已修）：`-2.0×blocked` 加性门槛让"干净但必死"
   候选压过"贴障但可行"候选。修复：`selector` 增加**结构门**（必经物体邻域，
   有合规候选在场时绕物体者垫底）与**零预测门**（有 pred>0.02 候选在场时，
   WM 判 ≈0 的候选垫底）。
3. **候选名 `graph:S>S` 误导**（已修）：`query` 命名改为记录边链终点序列。

修复效果（familiar）：图候选真实执行 0/20→11/15（trace），frozen 0.27→0.83=scratch；
E3b 密封墙 0.70 无回归。

**E3 修复后遗留（2026-09-28 evolve 闭环后更新）**：

- ~~evolve < frozen~~ **已修**（0.53→0.83=其他模式，对照 trace 30 episode 零分歧，
  `trace_evolve.py`）。预想的"写回覆盖干净模式"**没有发生**（trace 零模式覆盖）；
  真实机制：写回使图从 10 条边膨胀到 41 条，其中 S→G 捷径边（几何最短、单集
  成功样本即成功率 1.0）被纯距离 Dijkstra 选中，其候选又被结构门拦掉，选择权
  落到必败的 bank 重写候选。修复=把"抓取阶段必经物体锚点"变成**图搜索约束**：
  Dijkstra 状态=(锚点,阶段)，阶段 0=未抓、途经 O_* 翻转为 1，终点必须取 (G,1)。
- **unfamiliar 经验模式卡 0.33——根因已定位（trace_unfamiliar.py）**：陌生障碍
  （3 个，训练只见 2 个）下 WM 对**全体**候选预测坍缩至 ≈0（失去区分度，并非判死），
  选择退化到代价/风险项掷骰子，经验系候选在掷骰中挑中撞墙路线
  （实测 frozen 8/30 vs scratch 18/30，失败几乎全是 gripper_collision）。
  零预测门在此机制下还会放大噪声（task1：pred=0.023 恰过阈值的必撞路线压过
  全零好路，把 scratch 也拖到 0/5）。
  **负结果（已回退）**：直接把 1~4 障碍布局混入 WM 训练数据——15 维"最近障碍"
  特征无法条件化环境密度，稠密场景高频碰撞抬高全局危险先验，**熟悉场景预测也
  坍缩**（E3 0.83→0.00、E1 pairwise 0.48<随机）。治本需密度条件特征+扩容或
  事件流均衡；~~2026-09-28 决定：接受 unfamiliar 经验短板为已知边界~~
  **2026-11-16 更新：belief-TTT（融合①）在不改训练分布的前提下把 unfamiliar
  经验模式 0.27→0.70**——坍缩是"测试时信念失配"而非必须重训的容量问题；
  密度条件特征+扩容降级为可选未来工作。墙上 0.70 的对照（WM 保留区分度）仍是素材。
- ~~零预测门副作用~~ **已重设计**（2026-09-28）：绝对阈值悬崖换成
  **坍缩检测 + 几何安全回退**——max pred < 0.05 判定 WM 无区分度，改按
  "blk=0 优先 → 最小净空裕度大者优先 → 代价小者优先"排序，WM 有判断力时
  悬崖仍保留（识破捷径死路的功劳不丢）。效果：scratch unfamiliar
  **0.77 → 0.97**（反超旧基线 0.93），familiar 四模式 0.83 与 E3b 0.70 均无回归。
- 写回来源观察：`agent.act` 编译的是**整条执行轨迹**（非规划路点），产生
  G→P→O→P→G 类回头环边；阶段约束下已无害，但"写回记执行还是记计划"待定。
- ~~演化在墙场景仍零增长（6→6 边）~~ **2026-11-16 融合②后已增长**（序贯墙流
  6→28 边、3 次 VOI 探查），但成功率持平——"自进化"的**成功率增益**主张仍未证明。

## 2026-11-16 文献融合（SCOUT belief-TTT + EmbodiedRSI Beta/VOI）

动机：两个已确诊缺口——① unfamiliar 经验 0.33（WM 预测坍缩，训练分布无法朴素扩）；
② evolve≡frozen（写回只记账、图零增长或膨胀出死边）。对应融合 2026 年 9–10 月两篇：
SCOUT（arXiv:2609.36107，测试时只更新共享 belief 潜变量、权重冻结）与
EmbodiedRSI（arXiv:2610.10498，Beta 假设置信 + 信息价值驱动的主动试验）。

**融合① belief-TTT（`run_belief.py`，belief_dim=32，n=30/格，Wilson95）**：
坍缩触发（max pred<0.05）→ 独立探针环境沿几何可行候选采真实转移（碰撞占比>0.25
则放弃）→ 200 步 Adam 更新 FiLM belief → 重规划。结果：

| 场景 | scratch | frozen_graph | evolve_graph |
|---|---|---|---|
| novel_unfamiliar（基线→融合） | 0.80→**0.93 [0.79,0.98]** | 0.27→**0.70 [0.52,0.83]** | 0.27→**0.70 [0.52,0.83]** |
| novel_familiar | 0.83 | 0.83（零触发） | 0.83（零触发） |

unfamiliar 6 任务中 4 个触发适应；familiar 图模式零触发=机制只在失配时介入。
剂量-反应定参（bd 8/16/32 × steps 60/200/500）：bd=32、200 步、lr=1e-2
（探针碰撞率预测 0.306→0.021 vs 真实 0.016）。belief 梯度经有限差分逐元素验证。
**回归**：run_all 全格与 4d2d9b7 基线逐位一致（belief_dim=0 路径未动）、
E3b 0.70 [0.52,0.83] 不变、smoke 全过；旧 WM pickle 兼容加载。

**融合② Beta/VOI 主动演化（`run_evolve.py [--wall]`，序贯流 12 任务×3 seed）**：
边级 Beta(1+succ,1+n−succ) 后验；VOI=期望方差减少，按 voi/(几何代价+0.1) 排序、
只探当前图路径上的决策相关边（阈值 0.025），独立环境单段试执行后写回；
成败都编译写回，n≥2 且成功率<0.45 的边被查询排除；evolve 查询 k=3 多路径。
两模式都开 belief 适应（公平对照：唯一差异=演化机制）。结果：

| 流 | 模式 | 前半→后半成功率 | 步数 | 图（起→终） | VOI 探查 |
|---|---|---|---|---|---|
| 普通（fam/unf 交替） | frozen | 0.50→0.67 | 24.0 | 10 边（不变） | 0 |
| 普通 | evolve | 0.50→0.67 | 24.0 | 10→**70 边**（good 47） | 1 |
| 密封墙 | frozen | 0.83→0.89 | 26.6 | 6 边（不变） | 0 |
| 密封墙 | evolve | 0.83→0.89 | 26.6 | 6→**28 边**（good 27） | 3 |

**诚实口径：机制正、行为平**——验证性记忆增长 + 失败剪枝 + 决策相关探查全部
发生，但成功率与步数两流均与 frozen 持平。墙流残余失败为随机 grasp_failure
（接近对齐），在记忆机制作用域之外。**归因洞见：旧 E3 里"演化带来的增益"
很大程度是 WM 坍缩伪影**——belief 适应修好选择后，frozen/evolve/scratch 收敛。
论文写法：演化主张限定为"可验证的记忆生长与质量控制"，不主张成功率增益。

复现：`python run_belief.py`（~150s）、`python run_evolve.py`（~70s）、
`python run_evolve.py --wall`（~110s）；结果 `results/metrics_belief.json`、
`metrics_evolve.json`、`metrics_evolve_wall.json`。

- **E5 轨迹质量（2026-11-16，配对检验，`run_quality.py`）**：familiar 同成功率
  0.83 下，图模式 vs scratch 同 (task,seed) 双成功配对（n=23）：
  **路径长度 −0.118 [−0.189,−0.047]（短 7.1%，显著）**、
  **最小净空 +0.0045 [+0.0019,+0.0071]（显著更安全）**；
  累计转角 +35°（CI 含 0，平滑度持平）、步数 −1.3（CI 含 0）。
  unfamiliar 方向一致（n=10，−0.097 [−0.161,−0.033]，样本小有选择偏差，仅作佐证）。
  主张：**同等成功率下轨迹更短、离障碍更远**。详见「E5 三轴测量」节。

## E5 三轴测量（2026-11-16：轨迹质量 / 点数经济 / 规划时延）

动机：成功率持平的格子需要其他可辩护的优越性轴。三轴全部实测，赢的进主张、输的撤销。
协议：E3/E3b 同 WM、同 learner、同种子复跑（成功率逐格互验一致），每 episode 记录
路径长度/累计转角/最小净空/插点/剪枝/重规划/调度路点数/plan() 时延；
质量主口径=成功 episode，显著性=同 (task,seed) 双成功逐对差值 CI（`run_quality.py`
→ `results/metrics_quality.json`，含逐 episode 原始行）。

- **A 轨迹质量：赢（两个显著轴）**。familiar（双方 0.83，n=23 对）：
  路径长度差 **−0.118 [−0.189,−0.047]**（−7.1%，11 胜 3 负 9 平）、
  最小净空差 **+0.0045 [+0.0019,+0.0071]**（10 胜 0 负）；
  转角 +35° [−12,+83] 与步数 −1.3 [−2.7,+0.1] 均不显著。
  代价如实报：调度路点 +1.65 [+0.61,+2.69]（图模式点更多，见 B）。
  unfamiliar 佐证：n=10 对路径 −0.097 [−0.161,−0.033]（双成功子集有选择偏差，不作主证据）。
  墙场景 scratch 零成功、无配对可比。fixed_bank 与 scratch 逐位同轨（familiar）。
- **B 点数经济："更少的点"撤销，"同等预算点放得对"成立**。
  E2b 复跑（成功率逐位不变 0.846/0.760，p<1e-4）：adaptive **15.36 点/ep** vs
  fixed_sparse 5.83（插 7.6、剪 0.28、重规划 0.6/ep）——扰动下多花 ~9.5 点
  买回 +0.086 显著成功率，按需付费。E2 静态：adaptive 13.13 ≈ dense 12.67
  （**同等点预算**）而成功率 **0.90 vs 0.57**——赢在点的 placement 不是数量。
  论文口径：不主张更少点；主张"同预算下门控布点显著优于均匀加密 + 扰动下按需付费"。
- **C 规划时延：输，撤销"经验摊销算力"主张**。familiar plan() 均耗时：
  scratch 111ms、fixed_bank 388ms、frozen 446ms、evolve 479ms——图模式候选池
  （图查询+bank 重写+保底直连）全部过 WM 打分，反而更慢。不写进论文。

## 两层仿真规划

- **2D 快速层**（本仓库）：纯 numpy，演化类实验可跑数千 episode。
- **MuJoCo 高保真层**：复用 `D:\Arvix\sandbox` 房间沙箱（6-DOF 臂 + cube/cylinder/ball，含 T2 抛物线顶点接球任务），其 M2 已有 S_direct/S_detour 骨架选择、风险门控执行和已训练世界模型（`sandbox/models/*.pt`）。待接入：`SandboxAdapter` 把技能图产出的路标点序列转成 EE 骨架（approach→grasp→lift→carry→place）执行，与 M2 固定骨架对比（运行环境：`D:\Arvix\.venv`，mujoco 3.12 + torch 2.13）。
