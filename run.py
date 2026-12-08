"""
带 viewer 的主循环：9 个关节在同一个 1 kHz tick 里一起读状态、一起发命令。

    mjpython run.py                                       # DLS，拖动黄色目标让 TCP 跟随
    mjpython run.py -c qp                                 # 换 controller：dls | qp | mink | 任意 .py 文件
    mjpython run.py -c mink --params results/tuned/mink.json
    mjpython run.py -s S3_fig8 --loop                     # 播放标准场景（scenarios.py 里的名字）
    mjpython run.py --mount 90 --tool none
    mjpython run.py --sim wrist_kp=74,16.5 wrist_kd=2.6,0.58   # 改仿真参数（SimConfig 的任何字段）

macOS 必须用 mjpython；Ubuntu 上直接 python run.py。

拖动目标：双击黄色小球选中它 → Ctrl + 右键拖 = 平移，Ctrl + 左键拖 = 旋转。
推机器人：双击某个连杆 → Ctrl + 右键拖。
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import scenarios
from common import TaskTarget, rot_error
from controllers import load_params, make_controller
from runner import tick
from sim_backend import SimBackend, SimConfig


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--controller", default="dls")
    ap.add_argument("--params", help="tune.py 输出的 json")
    ap.add_argument("-s", "--scenario", help=f"播放场景：{', '.join(scenarios.ALL)}；不给就是拖动模式")
    ap.add_argument("--loop", action="store_true", help="场景播完从头再来")
    ap.add_argument("--mount", default="0", choices=("0", "90"))
    ap.add_argument("--tool", default="probe", choices=("probe", "none"))
    ap.add_argument("--sim", nargs="*", default=[], help="SimConfig 字段覆盖，例如 delay_steps=3")
    ap.add_argument("--duration", type=float, help="仿真这么多秒后自动退出（不给就一直跑到关窗口）")
    args = ap.parse_args()

    cfg = SimConfig().override(mount=args.mount, tool=args.tool, **dict(kv.split("=", 1) for kv in args.sim))
    backend = SimBackend(cfg, target_marker=True)
    ctrl = make_controller(args.controller, cfg.mount, cfg.tool, load_params(args.params), tcp_site=cfg.tcp or None)
    m, d = backend.model, backend.data
    mocap = m.body("target").mocapid[0]
    p0, R0 = ctrl.fk(ctrl.q_rest)
    sc = scenarios.build(args.scenario, p0, R0) if args.scenario else None

    def reset():
        backend.reset()
        ctrl.q_ref = None
        d.mocap_pos[mocap] = p0
        d.mocap_quat[mocap] = _quat(R0)

    reset()
    print(f"controller = {args.controller}（{ctrl.p}）\nmount = {cfg.mount}, tool = {cfg.tool}, "
          f"{'场景 ' + args.scenario if sc else '拖动模式：双击黄色小球，Ctrl+右键拖动'}")

    try:
        viewer_ctx = mujoco.viewer.launch_passive(m, d)
    except RuntimeError as e:
        raise SystemExit(f"{e}\n→ macOS 上请用 mjpython run.py ...") from None

    with viewer_ctx as viewer:
        viewer.opt.sitegroup[4] = 1                       # 显示 TCP site
        k, wall0, sim0, last_print = 0, time.perf_counter(), d.time, 0.0
        comp = []
        while viewer.is_running() and (args.duration is None or d.time < args.duration):
            frame = time.perf_counter()
            while d.time - sim0 < time.perf_counter() - wall0:          # 物理和控制都按 1 kHz 追上墙钟
                if sc:
                    if k >= sc.N:
                        if not args.loop:
                            k = sc.N - 1
                        else:
                            reset()
                            k, wall0, sim0 = 0, time.perf_counter(), d.time
                    target = sc.target(k)
                    d.mocap_pos[mocap], d.mocap_quat[mocap] = target.pos, _quat(target.rot)
                    force = sc.force[min(k, sc.N - 1)]
                else:
                    R = np.zeros(9)
                    mujoco.mju_quat2Mat(R, d.mocap_quat[mocap])
                    target, force = TaskTarget.static(d.mocap_pos[mocap].copy(), R.reshape(3, 3)), None
                tick(backend, ctrl, target, force)
                comp.append(ctrl.compute_us)
                k += 1
                if time.perf_counter() - frame > 0.05:                  # controller 太慢就别卡死画面
                    wall0 += time.perf_counter() - frame - 0.05
                    break
            viewer.sync()
            if d.time - last_print >= 1.0:
                x, R = backend.tcp_pose()
                e_p = np.linalg.norm(target.pos - x) * 1e3
                e_o = np.rad2deg(np.linalg.norm(rot_error(target.rot, R)))
                print(f"t={d.time:6.1f}s  TCP 误差 {e_p:6.2f} mm  {e_o:5.2f}°  "
                      f"wrist q = {np.rad2deg(d.qpos[7]):6.1f}°, {np.rad2deg(d.qpos[8]):6.1f}°  "
                      f"controller {np.mean(comp):5.0f} µs/tick")
                comp, last_print = [], d.time
            time.sleep(max(0.0, 1 / 60 - (time.perf_counter() - frame)))


def _quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


if __name__ == "__main__":
    main()
