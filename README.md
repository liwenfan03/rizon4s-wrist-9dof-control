# rizon4s-wrist-9dof-control — Flexiv Rizon 4s + 2-DoF wrist（9-DoF）controller

MuJoCo 仿真 → sim2real。9 个关节当成一台机器人控制：同一个 1 kHz RT tick 里读 9 个关节、发 9 个关节的命令。

- J1–J7：Flexiv Rizon 4s，RT joint impedance（kinematic controller）或 RT joint torque（OSC），真机：Ubuntu + RDK C++
- J8 pitch / J9 roll：高擎 S2 5036 / 4530，MIT 模式，CAN-FD（驱动在 `~/Documents/research/hightorque_s2`）
- 模型：`models/rizon4s-wrist-9dof-mujoco/`（git submodule）。末端默认是空的（探头在 XML 里注释掉了），工具安装面是 site `tool_flange`；mount 和以后的工具在 `robot_model.py` 里加载时选

```bash
git clone --recursive https://github.com/liwenfan03/rizon4s-wrist-9dof-control.git
python3 -m venv ~/arm-env && source ~/arm-env/bin/activate && pip install -r requirements.txt
```

已经 clone 过、但子模块是空的：`git submodule update --init`。

## 怎么跑

下面的命令可以直接复制粘贴：注释都单独占一行，不跟在命令后面（zsh 默认不认行尾的 `#` 注释，会把它当参数传给程序）。

```bash
source ~/arm-env/bin/activate

# 0. 网页（推荐从这里开始），浏览器打开 http://127.0.0.1:8780。在「实时仿真」页选 controller、打开 MuJoCo 窗口
python ui/server.py

# 1. 带 viewer 的仿真（macOS 用 mjpython，Ubuntu 用 python）。窗口右侧画期望 vs 实际曲线，按 6/7/8/9 切换
mjpython run.py
mjpython run.py -c qp -s S3_fig8 --loop
mjpython run.py -c osc --params results/tuned/osc.json -s S4_orient --loop --plot 8
mjpython run.py --mount 90

# 2. 评价体系：controller × 标准场景 + 鲁棒性 → results/<tag>/REPORT.md（约 15 s）
python benchmark.py
python benchmark.py -c dls,qp,mink,osc --params dls=results/tuned/dls.json qp=results/tuned/qp.json mink=results/tuned/mink.json osc=results/tuned/osc.json --tag tuned
# 当前推荐：qp_v3 = 新 sim（2026-12-09 实测的 wrist）上调的两级 QP + k_man（往 manipulability 大的方向走）；
# run.py 不给 --params 时 qp / qp_cpp 就用它。消融实验（含 barrier、rest_pitch 的全开版 qp_v3_full）见 results/v3/ABLATION.md
python benchmark.py -c qp,qp_cpp,osc --params qp=results/tuned/qp_v3.json qp_cpp=results/tuned/qp_v3.json osc=results/tuned/osc.json --tag v3
# 对照：旧参数（qp_v2_matched，奇异处理关）在新 sim 上
python benchmark.py -c qp_cpp --params qp_cpp=results/tuned/qp_v2_matched_nosing.json --tag v3_oldparams
# 旧的结果（旧 sim，wrist gains 50 Nm/圈；新 sim 的默认值已经变了，要复现得自己加 --sim 把旧值写回去）
python benchmark.py -c qp,qp_cpp,osc --params qp=results/tuned/qp_v2.json qp_cpp=results/tuned/qp_v2.json osc=results/tuned/osc.json --tag v2

# 3. 自动调权重 → results/tuned/<controller>.json
python tune.py -c dls
# qp_v3 是两步调出来的：先调基本参数 + 自适应阻尼，再固定它们、只调奇异处理的参数（约 4 + 3 分钟）
python tune.py -c qp_cpp --base results/tuned/qp_v2_matched.json --n 120 --rounds 3 --out results/tuned/qp_v3_base.json
python tune.py -c qp_cpp --base results/tuned/qp_v3_base.json --only man_alpha,man_ratio,k_man,rest_pitch,lam_max,sigma_eps --space sigma_eps=0.02,0.5 rest_pitch=-60,60 --n 90 --rounds 3 --seed 1 --out results/tuned/qp_v3_full.json
# 消融发现只有 k_man 起作用 → 精简版：qp_v3_full 里 man_alpha、rest_pitch 改成 0（存成 base.json），只重调这三个
python tune.py -c qp_cpp --base base.json --only k_man,lam_max,sigma_eps --space sigma_eps=0.02,0.5 k_man=0.1,3 --n 60 --rounds 3 --seed 2 --out results/tuned/qp_v3.json

# 环境自检 / 模型检查
python examples/hello_sim.py --headless 5
python check_model.py models/rizon4s-wrist-9dof-mujoco/scene_mount0.xml --key home
```

`run.py` 默认 controller 是 qp_cpp + `results/tuned/qp_v3.json`。机器人从 controller 自己的平衡姿态开始（不是 home）：
TCP 在 home 的位姿上，k_man 把 wrist 从 J8 = 0（J7 ∥ J9）挪开：
mount 0：J1–J9 = 12.4 −22.7 4.3 78.2 −8.0 11.6 −6.8 6.3 24.7°；mount 90：11.4 −32.3 17.7 91.0 −80.5 −13.4 36.0 −9.7 9.9°
（启动时会打印；真机上也从这个姿态开始）。benchmark 同样先收敛再跑场景。qp_v3 是在 mount 0 上调的。
`run.py` 不加 `-s` 就是拖动模式：双击黄色小球选中，Ctrl + 右键拖动目标。`-c` 可以是 dls | qp | mink | osc | qp_cpp | dls_cpp | 任意 .py 文件；
`--sim` 可以改 SimConfig 的任何字段（例如 `--sim wrist_kp=48.6,16.2 delay_steps=3`）。

## 实时仿真：网页 + MuJoCo 窗口

网页「实时仿真」页是主界面：选 controller（显示对应的文件）/ 参数 / 场景，点「打开 MuJoCo 窗口」。窗口开着的时候改下拉框、
点「切换」立刻生效，不用关窗口；「从头开始」让机器人回到 home 重新跑。网页上实时画期望 vs 实际（TCP 位置 / 姿态 / 关节角 /
关节力矩 / 误差来源）和几个数字卡片（当前误差、最大力矩、最小限位余量、计算时间）。

时间轴：横轴 T = 窗口打开以来的总时间，循环播放的下一圈、切换 controller、从头开始都**不清空**，只画一条竖线
（粗虚线 = 切换 / 从头开始，细点线 = 下一圈）。
- 「时间范围」：10 s / 30 s / 2 min / 10 min / 全部，默认跟随最新的数据。
- 在大图上横着拖一段 = 放大那一段（停止跟随）；双击或点「▶ 回到最新」= 恢复跟随。
- 「总览」条：从头到现在的 TCP 位置误差，蓝色阴影 = 大图正在看的范围；在总览上拖一段 / 点一下也能跳过去。
- 「每一段的成绩」表：每次切换 / 从头开始算新的一段，列出 RMS / max 误差、最大力矩、最小限位余量、计算时间；点一行 = 放大到那一段。
  拿来在实时仿真里粗略比较 controller（同一个场景、各跑几圈）；严格比较看「成绩单」。
- 网页保留最近 60 s 的全部样本（100 Hz），更早的每 0.1 s 留一个（留误差最大的那个，尖峰不丢），最多 30 min。
  刷新网页会丢掉网页里的历史，只能从 run.py 那边补回最近 60 s。

自己写 controller：照 `controllers/qp.py` 写一个 .py（里面定义 `class Controller`），放进 `controllers/`，网页上点「↻ 刷新列表」就能选。

在终端里直接跑 `mjpython run.py ...` 也行，网页一样能看到数据、一样能切换（run.py 默认在 127.0.0.1:8781 开实时通道，`--no-live` 关掉）。
通道只收 JSON 命令，controller 名字和参数文件在 dashboard 和 run.py 两边都校验（只允许内置的、`controllers/` 里的 .py、`results/` 里的 .json）。

### MuJoCo 窗口里的曲线

窗口右侧也画最近 10 秒的曲线（长时间轴在网页上）：**白线 = 期望，蓝线 = 实际**（蓝线画在上面，只看到蓝线 = 两条重合）。在 MuJoCo 窗口里按键切换：

| 键 | 曲线 | 期望（白） | 实际（蓝） |
|---|---|---|---|
| 6 | TCP 位置 x / y / z + 位置误差 | 场景目标 / 拖动的黄色小球 | 真实 TCP |
| 7 | TCP 姿态：绕世界 x / y / z 转了多少度（相对起始姿态）+ 姿态误差 | 目标姿态 | 真实姿态 |
| 8 | 关节角 J1–J9 | controller 发给驱动器的关节角命令 | 实际关节角 |
| 9 | 关节力矩 J1–J9 | 驱动器的力矩命令（限幅前） | 实际作用在关节上的力矩（限幅后） |

再按一次同一个键隐藏曲线；`--plot 8` 指定一打开显示哪页，`--plot off` 不显示。MuJoCo 的字体只有 ASCII，所以窗口里的标题是英文。
右侧的关节 / 控制滑条面板默认收起（Shift+Tab 打开）。OSC 是力矩控制，没有关节角命令，关节角页只画实际值。
仿真里力矩"命令"和"实际"只在顶到上限时不同；真机上"实际"换成测到的力矩（Flexiv 关节力矩传感器 / 高擎电流估计）。

## 可视化 dashboard（`ui/`）

`python ui/server.py` 打开本地网页（只监听 127.0.0.1，标准库实现；画图用 Plotly，从 CDN 加载，需要联网）。四页：

| 页 | 内容 |
|---|---|
| 实时仿真 | 见上一节 |
| 比较 | 左边勾选几个 controller（可以来自不同的 run），选一个场景和一个信号：TCP 位置 / TCP 姿态 / 关节角 / 关节力矩 / 误差来源。期望（虚线）和每个 controller 的实际值（彩色实线）叠在同一张图上，所有小图的时间轴一起缩放。下面一张简表：这个场景里每个 controller 的误差、力矩、限位余量，及格 ✓ 不及格 ✗ |
| 成绩单 | 全部 15 项指标的值和及格线、「离及格线多远」条形图、鲁棒性热力图 |
| benchmark / 调参 | 发起 benchmark / tune，看进度和日志，跑完点「在比较页查看」 |

网址可以带参数直接打开某一页，例如 `http://127.0.0.1:8780/?scen=S5_limits&sig=q`（sig = pos | ori | q | tau | err）。

数据来源：`benchmark.py` 每次运行写 `results/<tag>/metrics.json`（指标）、`meta.json`（配置）、`series.npz`（100 Hz 时间序列，不进 git）。
旧的 run 没有新版的 `series.npz`，只能看成绩单，用同样的设置重跑一次即可。端口：网页 8780，run.py 实时通道 8781（hightorque_s2 的 live 窗口用 8765，不冲突）。

## C++ 核心（`cpp/`，部署用）

DLS 和 QP 的 C++ 版本（MuJoCo C API + Eigen + DAQP），数学和 Python 版完全相同，供真机 1 kHz 循环使用；用 pybind11 接回 Python，
所以 benchmark / dashboard 里可以直接选 `qp_cpp` / `dls_cpp`，跑的就是部署时那份代码。

编译，然后和 Python 版逐 tick 对比（差 ≤ 1e-11），再在 benchmark 里并排跑：

```bash
cmake -S cpp -B cpp/build -DPython_EXECUTABLE=$HOME/arm-env/bin/python && cmake --build cpp/build -j
python cpp/tests/compare_with_python.py --mount 0,90
python benchmark.py -c qp,qp_cpp --params qp=results/tuned/qp.json qp_cpp=results/tuned/qp.json --no-robust
```

实测（M4 Pro，macOS，回放 S2–S6 的目标）：QP（两级）每 tick 中位数 1.8 µs、p99 2.4 µs（只解第 1 级是 1.1 / 1.4 µs），DLS 2.3 / 2.4 µs，循环里 0 次堆分配。Ubuntu 上还没编译过（CMake 已经处理了 Linux 的路径）；
`cpp/build/bench_tick --rt` 在 Linux 上开 SCHED_FIFO + mlockall 测真正的最坏情况。mink 是纯 Python，不能部署。

## 架构

```
 目标（mocap / 场景轨迹）
   │ TaskTarget(pos, rot, vel, omega)
   ▼
 controllers/*.py ── 1 kHz ── IK：名义模型算 FK / J / g(q) ──► JointCommand(q_des, dq_des, tau_ff)
                              OSC：名义模型算 M / h / J  ──► JointCommand(tau_ff = 全部力矩, mode="torque")
   ▲                                                              │
   │ JointState(q, dq, tau)                                       ▼
 backend：read_state() / send_command() / step()
   ├─ sim_backend.py   MuJoCo（plant）+ 模拟 Flexiv 关节阻抗（固定 payload 的重力补偿）+ 模拟高擎 MIT（含摩擦）
   │                   mode="torque"：Flexiv RT joint torque + MIT kp = kd = 0
   │                   + 扰动：质量 / 转子惯量 / 摩擦 / 延迟 / 噪声 / 法兰偏差
   └─ real_backend.py  （之后）Ubuntu，C++ 1 kHz：Flexiv RDK RT + hightorque_s2
```

| 文件 | 内容 |
|---|---|
| `common.py` | `JointState` / `JointCommand` / `TaskTarget`，姿态工具 |
| `robot_model.py` | `load_model(mount, tool)`；`ARMATURE_EST`（转子惯量估计）；`wrist_gains(model)`：按模型的等效惯量算 wrist MIT 增益（换工具后重算） |
| `sim_backend.py` | `SimConfig`（所有仿真参数和扰动）+ `SimBackend` |
| `controllers/base.py` | 所有 IK 共用：期望 TCP 速度、q_ref 积分、限幅、重力前馈；wrist 的 IK joint limit（`wrist_lim_pitch` / `wrist_lim_roll`，默认 ±80° / ±170°，比硬件 ±90° / ±180° 留余量；MJCF 不改） |
| `controllers/dls.py` | A1：加权阻尼最小二乘 + 零空间 posture / 限位排斥（闭式解） |
| `controllers/qp.py` | A2a：自己写的两级 QP（daqp）。第 1 级 TCP task：硬限位 + 速度 + 加速度约束（box bounds），关节速度接近 velocity limit 时逐渐提高 cost（soft velocity limit），自适应阻尼（`lam_max` / `sigma_eps`，和 DLS 同一个规则）；第 2 级 null-space task（strict priority，等式约束 J·dq = J·dq₁）：posture + joint-limit avoidance（wrist 回中），可选的奇异处理：manipulability barrier（`man_alpha` / `man_ratio`）、往 manipulability 大的方向走（`k_man`）、posture 目标里的 J8 角度（`rest_pitch`） |
| `controllers/mink_ik.py` | A2b：mink 库的 QP IK（纯 Python，只用来在仿真里对照，不能放进 C++ 实时循环） |
| `controllers/osc.py` | B：OSC 动力学 controller，直接输出 9 个关节力矩（教科书版：M⁻¹ 分配冗余，软限位） |
| `scenarios.py` | 评价用的标准场景 S1–S6、S8（wrist singular alignment）、S9（workspace 边缘） |
| `metrics.py` | 指标、及格线、成绩单、调参代价 |
| `runner.py` | 一个 tick 的循环 + 无头跑一个场景 |
| `benchmark.py` / `tune.py` / `run.py` | 评价 / 调权重 / 带 viewer 的仿真（窗口里画期望 vs 实际曲线） |
| `ui/server.py`、`ui/live.py`、`ui/static/` | 网页后端、run.py 的实时通道（数据 + 切换命令）、网页 |
| `ui/viewer_plots.py` | MuJoCo 窗口里的实时曲线（run.py 用） |
| `cpp/`、`controllers/*_cpp.py` | C++ 核心 + pybind11 wrapper |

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
| 跟踪位置误差 RMS / max | < 2 / 5 mm | S3–S5、S8、S9 最差 |
| 跟踪姿态误差 RMS | < 1° | S3–S5、S8、S9 最差 |
| 阶跃调节时间 / 超调 | < 0.5 s / 5% | S2 |
| 力矩峰值 / 饱和时间 | < 70% / 0 | 全部 |
| 力矩高频成分 | < 1% 上限 | 全部 |
| 关节限位余量 | > 10% 行程 | 全部 |
| 循环漂移（6 圈） | < 1° | S6 |
| 鲁棒性退化比 | < 2× | S7（8 种扰动） |
| 计算时间 p99（Python） | < 300 µs | S3 |

TCP 误差还拆成 IK 误差 / arm 伺服误差 / wrist 伺服误差，用来看问题出在哪一层。REPORT 里还有一张奇异诊断表（只做参考）：
不加权 J 的 σ_min 最小值、|J8| < 5° 的时间比例、关节速度峰值 / velocity limit。

## 已知的估计值（真机上要替换）

- Flexiv 关节刚度 `arm_K`：用 `robot.info().K_q_nom` 或自己 `SetJointImpedance` 的值
- J1–7 的转子惯量 `armature`、wrist 力矩上限（MJCF 里是 ±12 N·m）：要电机规格书
- 关节速度上限 `JOINT_VMAX`（controllers/base.py）
- 法兰位置：模型 README 说可能和实机差 39 mm，没有核实

## wrist 的实测值（2026-12-09，wrist 朝上放在桌上、空 EE；sim 默认已经用这些）

| | J8 pitch（5036） | J9 roll（4530） | 来源 |
|---|---|---|---|
| 总惯量 | ≈ 0.009 kg·m² | ≈ 0.0055 kg·m² | `s2_tool kp-sweep` 的阶跃拟合 |
| → `ARMATURE_EST[7:9]` | 0.0086 | 0.0054 | 总惯量 − 模型连杆的 M_ii（0.0004 / 0.0001） |
| 库仑摩擦 `frictionloss` | 0.241 N·m | 0.078 N·m | 恒速往返（±15 … ±120 °/s） |
| 粘滞 `damping` | 0.031 N·m·s/rad | 0.0064 N·m·s/rad | 同上 |
| MIT kp / kd | 350 Nm/圈 / 6.2 Nm·s/圈 | 300 / 6.7 | 真机调好的值（J8 kp 上限 ~1000，J9 ~500） |
| 摩擦前馈 | 0.25 N·m | 0.08 N·m | 同上，`tanh(v / 0.005 圈/s)`，和 s2_tool 一样 |
| 编码器 | 14 bit（0.022°） | 14 bit | |

sim 的 wrist 摩擦用硬约束（`wrist_stiction=True`）：参考静止时关节真的卡在静摩擦死区里。MuJoCo 默认的软约束会慢慢 creep 回
目标，hold 误差只有真机的 1/3。验证：把当天在真机上回放过的 18 条 wrist 参考轨迹（3 套增益 × S2 / S3×3 / fig8 / S6）
放进 sim（手臂冻结、重力方向翻成 wrist 朝上），sim / 真机的 servo rms 几何平均 J8 1.09、J9 0.88（旧参数是 0.59 / 0.71）。

装上 UMI 以后：连杆部分的惯量会变（pitch 涨得最快：1 kg、重心在法兰外 75 mm 时约 3 倍），在模型里加上工具；转子惯量和摩擦不变。
kp 要重新用 `s2_tool kp-sweep` 找上限。`wrist_gains(load_model())` 按 ω = 40 rad/s、ζ = 0.7 算的增益（空 EE 时 J8 只要
≈ 90 Nm/圈）比真机能用的低，现在的默认增益比它硬
## 模型迁移和检查（Step 1–2，已完成）

- `tools/check_mesh_paths.py models/ [--fix]`：检查 / 修复 mesh 路径（package://、绝对路径 → 相对路径）
- `check_model.py <scene.xml> --key home`：nq/nv/nu、关节、质量、flange→wrist 变换、自碰撞、重力力矩 vs 上限
- `models/placeholder/scene.xml`：早期的占位模型，只用来测脚本
