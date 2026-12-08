"""
最小仿真示例：加载 9-DoF 模型 -> 放到 home 姿态 -> 纯重力补偿 -> 实时显示。

  mjpython examples/hello_sim.py                  # 开 viewer（macOS 上必须用 mjpython）
  mjpython examples/hello_sim.py --mount 90       # 90° L 形支架版本
  mjpython examples/hello_sim.py --tool none      # 去掉探头（TCP = wrist 输出端 tool_flange）
  mjpython examples/hello_sim.py --no-gc          # 关掉重力补偿，手臂会掉下去
  python   examples/hello_sim.py --headless 5     # 不开窗口，跑 5 s 仿真时间，打印漂移和速度

在 viewer 里: 双击选中一个 link，Ctrl + 右键拖动 = 给它施加外力。
纯重力补偿没有"刚度"，推开以后手臂不会回来——这正是后面要写 controller 的原因。
"""
import argparse
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # 让 examples/ 里能 import 项目根目录的模块
from robot_model import MOUNTS, TCP_SITE, load_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mount", choices=MOUNTS, default="0")
    ap.add_argument("--tool", choices=tuple(TCP_SITE), default="probe")
    ap.add_argument("--headless", type=float, metavar="SECONDS",
                    help="不开 viewer，直接跑这么多秒的仿真时间")
    ap.add_argument("--no-gc", action="store_true", help="关掉重力补偿")
    args = ap.parse_args()

    # 1) 加载模型。MjModel = 不变的东西（几何、质量、关节限位...），MjData = 会变的状态（qpos, qvel, ctrl...）
    model = load_model(args.mount, args.tool)
    data = mujoco.MjData(model)

    # 2) 设到 home 姿态，mj_forward 算一遍运动学/动力学（不推进时间）
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)
    q_home = data.qpos.copy()
    tcp = model.site(TCP_SITE[args.tool]).id

    # 3) "控制器"：每个仿真步调用一次，写 data.ctrl
    #    9 个 <motor> 的顺序 = 9 个关节的顺序；ctrl 单位 N·m
    #    qfrc_bias = 重力 + 科氏/离心力，静止时就是重力力矩 g(q)
    def controller():
        data.ctrl[:] = 0.0 if args.no_gc else data.qfrc_bias

    # ---------------- 不开窗口：用来做测试 / 批量实验 ----------------
    if args.headless:
        n = int(round(args.headless / model.opt.timestep))
        t0 = time.perf_counter()
        for _ in range(n):
            controller()
            mujoco.mj_step(model, data)      # 推进 1 个 timestep (1 ms)
        wall = time.perf_counter() - t0
        drift = np.abs(data.qpos - q_home).max()
        print(f"model   : mount {args.mount}, tool {args.tool}  nq={model.nq} nv={model.nv} nu={model.nu}"
              f"  dt={model.opt.timestep * 1e3:.1f} ms  mass={model.body_mass.sum():.3f} kg")
        print(f"sim     : {data.time:.2f} s sim in {wall:.2f} s wall  ->  {data.time / wall:.0f}x real time"
              f"  ({wall / n * 1e6:.1f} us / step)")
        print(f"drift   : max |q - q_home| = {drift:.2e} rad")
        print(f"TCP pos : {TCP_SITE[args.tool]} = {np.round(data.site_xpos[tcp], 4)} m")
        return

    # ---------------- 开窗口：launch_passive = 我们自己的循环控制仿真，viewer 只负责画 ----------------
    with mujoco.viewer.launch_passive(model, data) as viewer:
        wall0, sim0 = time.perf_counter(), data.time
        while viewer.is_running():
            frame_start = time.perf_counter()
            # 物理以 1 kHz 推进，追到和墙钟时间一致（这样看到的就是实时速度）
            while data.time - sim0 < time.perf_counter() - wall0:
                controller()
                mujoco.mj_step(model, data)
            viewer.sync()                    # 把最新状态交给 viewer 画，~60 Hz 就够
            time.sleep(max(0.0, 1 / 60 - (time.perf_counter() - frame_start)))


if __name__ == "__main__":
    main()
