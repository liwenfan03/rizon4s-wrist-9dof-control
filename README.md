# arm_ctrl — Flexiv 7DOF + 2DOF wrist (9DOF) controller

MuJoCo 仿真 → sim2real。当前进度：真实模型已 clone 到 `models/rizon4s-wrist-9dof-mujoco/`（它自己是一个 git repo，
更新用 `cd models/rizon4s-wrist-9dof-mujoco && git pull`），Step 2 检查通过（0 ERROR）。

```bash
python check_model.py models/rizon4s-wrist-9dof-mujoco/scene_mount0.xml --key home    # 0° mount
python check_model.py models/rizon4s-wrist-9dof-mujoco/scene_mount90.xml --key home   # 90° L 形支架
```

## 目录

```
arm_ctrl/
├── models/
│   ├── placeholder/scene.xml   占位 9DOF 模型（不是真实几何，只用来测脚本/搭框架）
│   └── (真实模型放这里: scene.xml, *.xml, *.urdf, meshes/)
├── tools/check_mesh_paths.py   Step 1: 检查/修复 mesh 路径（纯标准库，可在朋友电脑上跑）
├── robot_model.py              load_model(mount="0"|"90", tool="probe"|"none")：加载时用 MjSpec 增删探头，模型 repo 不改
├── examples/hello_sim.py       最小仿真示例 / 环境自检
├── check_model.py              Step 2: 模型检查脚本
└── requirements.txt
```

## 环境

```bash
source ~/arm-env/bin/activate        # 已建好: Python 3.13, mujoco 4.1.0, numpy, matplotlib
python -m mujoco.viewer --mjcf=models/placeholder/scene.xml
```

用 `mujoco.viewer.launch_passive` 的脚本必须用 `mjpython xxx.py` 运行（macOS 限制）。

```bash
mjpython examples/hello_sim.py                 # 真实模型 + 重力补偿 + viewer（--mount 90 / --tool none / --no-gc）
python   examples/hello_sim.py --headless 5    # 不开窗口，打印漂移和仿真速度（环境自检）
```

VSCode: 装 Python 扩展 → `Cmd+Shift+P` → *Python: Select Interpreter* → `~/arm-env/bin/python`。

## Step 1 迁移模型（在朋友电脑上操作）

1. 把 URDF、MJCF（以及所有 `<include file=...>` 引用到的 xml）、整个 meshes 文件夹放进同一个文件夹，例如 `models/`
2. 把 `tools/check_mesh_paths.py` 拷过去，运行：
   ```bash
   python3 check_mesh_paths.py models/          # 只检查
   python3 check_mesh_paths.py models/ --fix    # 自动把 package:// 和 /home/... 改成相对路径（会留 .bak 备份）
   python3 check_mesh_paths.py models/          # 再跑一次，应该 0 个问题
   ```
   - 如果是 `.xacro`，先在 ROS 环境里 `xacro robot.urdf.xacro > robot.urdf`
   - 提示 MISSING 的文件要在朋友电脑上找到并复制进来
3. 传到这台 Mac：最简单是压缩成 zip 发过来，解压到 `arm_ctrl/models/`；或者走 GitHub private repo（见下方）
4. 向朋友确认：
   - [ ] MJCF 和 URDF 哪个最新？
   - [ ] wrist 的质量/惯量是不是 CAD 算出来的？
   - [ ] MJCF 里有没有加 actuator？用的是什么类型？
   - [ ] base 有没有固定到 world（没有的话 nq 会是 16 而不是 9）

### Git（在 Mac 上）

```bash
cd ~/Documents/research/arm_ctrl
git init && git add . && git commit -m "init"
# 在 GitHub 网页上建一个 private repo，然后:
git remote add origin git@github.com:<你的用户名>/arm_ctrl.git && git push -u origin main
```
单个 mesh > 100MB 需要 Git LFS（`brew install git-lfs && git lfs install && git lfs track "*.stl"`），或者先简化 mesh。

## Step 2 检查模型

```bash
python check_model.py models/scene.xml                    # 或 models/xxx.urdf
python check_model.py models/scene.xml --flange flange --wrist wrist_base
```

会依次检查：nq/nv/nu 是否为 9 → 运动链树 → 关节顺序/范围/轴/阻尼 → 执行器 → 质量惯量
→ flange→wrist 变换和 wrist 轴方向 → qpos0 和随机姿态下的自碰撞（给出 `<exclude>` 建议）
→ 重力力矩 vs 力矩上限。最后汇总 ERROR / WARN，有 ERROR 时退出码为 1。

然后在 viewer 里拖关节滑块，对照实物检查每个轴的正方向和限位：
```bash
python -m mujoco.viewer --mjcf=models/scene.xml
```

URDF 直接读的注意点：MuJoCo 读 URDF 时默认只保留 mesh 文件名、去掉目录，所以 mesh 要和 urdf 放在同一目录，
或者在 URDF 的 `<robot>` 里加：
```xml
<mujoco><compiler meshdir="meshes" strippath="false" balanceinertia="true" discardvisual="false"/></mujoco>
```
