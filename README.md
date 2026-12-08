# arm_ctrl — Flexiv Rizon 4s + 2-DoF wrist（9-DoF）controller

MuJoCo 仿真 → sim2real。9 个关节当成一台机器人控制：同一个 1 kHz RT tick 里读 9 个关节、发 9 个关节的命令。

- J1–J7：Flexiv Rizon 4s，RT joint impedance（真机：Ubuntu + RDK C++）
- J8 pitch / J9 roll：高擎 S2 5036 / 4530，MIT 模式，CAN-FD（驱动在 `~/Documents/research/hightorque_s2`）
- 模型：`models/rizon4s-wrist-9dof-mujoco/`（git submodule，不要直接改；工具和 mount 在 `robot_model.py` 里加载时选）

```bash
git clone --recursive https://github.com/liwenfan03/arm_ctrl.git     # 已经 clone 过：git submodule update --init
python3 -m venv ~/arm-env && source ~/arm-env/bin/activate && pip install -r requirements.txt
```

## 怎么跑

```bash
source ~/arm-env/bin/activate

# 1. 带 viewer 交互（macOS 用 mjpython，Ubuntu 用 python）
mjpython run.py                                   # DLS；双击黄色小球，Ctrl+右键拖动目标
mjpython run.py -c qp                             # 换 controller：dls | qp | mink | 任意 .py
mjpython run.py -c mink --params results/tuned/mink.json -s S3_fig8 --loop
mjpython run.py --mount 90 --tool none

# 2. 评价体系：controller × 标准场景 + 鲁棒性 → results/<tag>/REPORT.md
python benchmark.py                               # 默认参数，约 15 s
python benchmark.py --params dls=results/tuned/dls.json qp=results/tuned/qp.json mink=results/tuned/mink.json --tag tuned
python benchmark.py -c dls --sim tool=none --tag noprobe          # --sim 可以改 SimConfig 的任何字段

# 3. 自动调权重 → results/tuned/<controller>.json
python tune.py -c dls

# 环境自检 / 模型检查
python examples/hello_sim.py --headless 5
python check_model.py models/rizon4s-wrist-9dof-mujoco/scene_mount0.xml --key home
```

## 架构

```
 目标（mocap / 场景轨迹）
   │ TaskTarget(pos, rot, vel, omega)
   ▼
 controllers/*.py ── IK，1 kHz ── 名义模型算 FK / J / g(q) ──► JointCommand(q_des, dq_des, tau_ff)
   ▲                                                              │
   │ JointState(q, dq, tau)                                       ▼
 backend：read_state() / send_command() / step()
   ├─ sim_backend.py   MuJoCo（plant）+ 模拟 Flexiv 关节阻抗（固定 payload 的重力补偿）+ 模拟高擎 MIT（含摩擦）
   │                   + 扰动：质量 / 转子惯量 / 摩擦 / 延迟 / 噪声 / 法兰偏差
   └─ real_backend.py  （之后）Ubuntu，C++ 1 kHz：Flexiv RDK RT + hightorque_s2
```

| 文件 | 内容 |
|---|---|
| `common.py` | `JointState` / `JointCommand` / `TaskTarget`，姿态工具 |
| `robot_model.py` | `load_model(mount, tool)`：加载时用 MjSpec 增删探头 |
| `sim_backend.py` | `SimConfig`（所有仿真参数和扰动）+ `SimBackend` |
| `controllers/base.py` | 所有 IK 共用：期望 TCP 速度、q_ref 积分、限幅、重力前馈 |
| `controllers/dls.py` | A1：加权阻尼最小二乘 + 零空间 posture / 限位排斥（闭式解） |
| `controllers/qp.py` | A2a：自己写的 QP（daqp），硬限位 + 加速度约束 |
| `controllers/mink_ik.py` | A2b：mink 库的 QP IK |
| `scenarios.py` | 评价用的标准场景 S1–S6 |
| `metrics.py` | 指标、及格线、成绩单、调参代价 |
| `runner.py` | 一个 tick 的循环 + 无头跑一个场景 |
| `benchmark.py` / `tune.py` / `run.py` | 评价 / 调权重 / viewer |

### 加一个新的 controller

复制 `controllers/dls.py`，改名，在里面写 `class Controller(IKController)`，只需要实现
`solve(self, J, v, q) -> dq`（把 6 维 TCP 速度 v 分配给 9 个关节）。然后：

```bash
mjpython run.py -c controllers/my_ik.py
python benchmark.py -c dls,controllers/my_ik.py
python tune.py -c controllers/my_ik.py
```

## 评价体系

| 指标 | 及格线 | 场景 |
|---|---|---|
| 静止位置 / 姿态误差 | < 0.5 mm / 0.2° | S1 |
| 自运动漂移 | < 0.5 °/min | S1 |
| 跟踪位置误差 RMS / max | < 2 / 5 mm | S3–S5 最差 |
| 跟踪姿态误差 RMS | < 1° | S3–S5 最差 |
| 阶跃调节时间 / 超调 | < 0.5 s / 5% | S2 |
| 力矩峰值 / 饱和时间 | < 70% / 0 | 全部 |
| 力矩高频成分 | < 1% 上限 | 全部 |
| 关节限位余量 | > 10% 行程 | 全部 |
| 循环漂移（6 圈） | < 1° | S6 |
| 鲁棒性退化比 | < 2× | S7（8 种扰动） |
| 计算时间 p99（Python） | < 300 µs | S3 |

TCP 误差还拆成 IK 误差 / arm 伺服误差 / wrist 伺服误差，用来看问题出在哪一层。

## 已知的估计值（真机上要替换）

- Flexiv 关节刚度 `arm_K`：用 `robot.info().K_q_nom` 或自己 `SetJointImpedance` 的值
- 转子惯量 `armature`、wrist 力矩上限（MJCF 里是 ±12 N·m）：要电机规格书
- 关节速度上限 `JOINT_VMAX`（controllers/base.py）
- wrist MIT 增益默认是 hightorque_s2 实测推荐的 kp = 50 Nm/圈、kd = 1 Nm·s/圈，摩擦前馈 0.18 / 0.09 N·m
- 法兰位置：模型 README 说可能和实机差 39 mm，没有核实

## 模型迁移和检查（Step 1–2，已完成）

- `tools/check_mesh_paths.py models/ [--fix]`：检查 / 修复 mesh 路径（package://、绝对路径 → 相对路径）
- `check_model.py <scene.xml> --key home`：nq/nv/nu、关节、质量、flange→wrist 变换、自碰撞、重力力矩 vs 上限
- `models/placeholder/scene.xml`：早期的占位模型，只用来测脚本
