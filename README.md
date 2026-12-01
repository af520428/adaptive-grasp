# adaptive-grasp

抓取-搬运的自适应规划算法验证系统（仿真可跑）。

核心链路：

1. **局部世界模型**对多条候选路径做预测验证，选出成功率更高的方案  
2. **执行期风险门控**：高风险段加密插点，低风险保持稀疏，必要时局部重规划  
3. **经验技能图**：从少量旧轨迹（如 A→B）编译关系锚点抽象；面对新颖起终点（如 A–C）再落地 / 演化写回，而不是只在写死骨架里二选一

仓库：https://github.com/af520428/adaptive-grasp

## 环境

- Python 3.10（验证于 3.10.11）
- 2D 快速层：`numpy`、`matplotlib`（见 `requirements.txt`）
- MuJoCo 3D 验证层：另需安装 `mujoco`（`envs/grasp3d.py`）

```bash
git clone https://github.com/af520428/adaptive-grasp.git
cd adaptive-grasp
pip install -r requirements.txt
# 可选 3D：
# pip install mujoco
```

## 快速开始

```bash
# 冒烟（约 30s；请用 -m）
python -m tests.test_smoke

# 主实验 E1/E2/E3（约 90s；--quick 更快）
python -m adaptive_grasp.experiments.run_all
python -m adaptive_grasp.experiments.run_all --quick

# 密封墙硬场景（需 results/_wm_wall_6_21.pkl）
python run_e3b.py

# 扰动恢复 / belief 适应 / 序贯演化 / 轨迹质量
python -m adaptive_grasp.experiments.e2b_disturbance
python run_belief.py
python run_evolve.py
python run_evolve.py --wall
python run_quality.py
```

结果写入 `results/`（`report.md`、`metrics*.json`、图）。

### MuJoCo 3D（可选）

```bash
PYTHONPATH=. python run_3d_train.py          # 采集 + 重训 + 校准
PYTHONPATH=. python run_e2b_3d.py --n-seeds 40
PYTHONPATH=. python run_e3b_3d.py
PYTHONPATH=. python run_3d_smoke.py --mode friction
```

## 目录

```
adaptive_grasp/
  envs/         2D / MuJoCo 3D 环境、布局、IK
  models/       集成世界模型（物体动力学 + 事件概率）
  planning/     候选生成 + 预测验证选路
  exec/         风险门控自适应插点执行器
  memory/       关系锚点技能图（编译 / 再落地 / 变异 / 写回）
  agent.py      四模式：scratch | fixed_bank | frozen_graph | evolve_graph
  experiments/  E1 选择质量 / E2 自适应 / E3 迁移 等
```

## 机制摘要

| 模块 | 做什么 |
|------|--------|
| 选路 | A* / 翼绕障 / 图查询等多候选 → WM 想象推演打分 → 选优 |
| 执行 | 段风险高则插点并再验证；低风险剪枝；偏差过大则局部重规划 |
| 技能图 | 轨迹 → 跨任务稳定的关系锚点；新起终点再落地；成败写回；evolve 可主动探查边置信 |
| belief（可选） | WM 权重冻结；预测坍缩时在线更新 FiLM belief 后重规划 |

对照模式里，**scratch** 从头规划，**fixed_bank** 固定结构库，**frozen_graph** 用冻结经验图，**evolve_graph** 允许写回与演化。

## 主要结果（摘要）

数字来自仓库内已复跑产物；完整表与 CI 见 `results/report.md` 与各 `metrics_*.json`。

| 实验 | 结论（诚实口径） |
|------|------------------|
| E3b 密封墙（2D） | scratch / fixed_bank = 0；frozen / evolve ≈ **0.70** — 经验图最强判决证据 |
| E3 常规 familiar | 四模式均约 **0.83**（图追平现算） |
| E3 unfamiliar | 基线经验模式弱；开 belief-TTT 后经验模式可提到约 **0.70** |
| E2 静态 | 自适应避开盲目稠密失败；**不主张**比稀疏更省点数 |
| E2b 扰动 | 自适应显著优于固定稀疏（2D McNemar 显著；3D 真实接触下仍显著） |
| E5 轨迹质量 | 同成功率下，图模式路径更短、净空更好（配对显著） |
| evolve vs frozen | 记忆可增长；**成功率增益尚未证明** |
| E3b-3D | 目前诚实阴性（窄隙模板精度不足，非物理不可穿） |

更细的归因、撤销主张与复现命令见 `HANDOFF.md`。

## 许可

未单独声明许可证前，保留所有权利。需要开源协议时再补 `LICENSE`。
