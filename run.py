"""
带 viewer 的主循环：9 个关节在同一个 1 kHz tick 里一起读状态、一起发命令。

    mjpython run.py                                       # 两级 QP（C++ 核心 qp_cpp，参数 qp_v3），拖动黄色目标让 TCP 跟随
    mjpython run.py -c dls                                # 换 controller：qp_cpp | qp | dls | osc | mink | 任意 .py 文件
    mjpython run.py -c mink --params results/tuned/mink.json
    mjpython run.py -s S3_fig8 --loop                     # 播放标准场景（scenarios.py 里的名字）
    mjpython run.py --mount 90
    mjpython run.py --sim wrist_kp=74,16.5 wrist_kd=2.6,0.58   # 改仿真参数（SimConfig 的任何字段）
    mjpython run.py -c osc --plot 8                       # 一打开就显示关节角曲线

macOS 必须用 mjpython；Ubuntu 上直接 python run.py。

网页（python ui/server.py →「实时仿真」页）可以：选 / 换 controller（不用关窗口）、换场景、从头开始，
并且实时画期望 vs 实际曲线。run.py 默认在 127.0.0.1:8781 开实时通道给网页用（--no-live 关掉）。

窗口右侧是实时曲线（最近 10 秒）：白线 = 期望，蓝线 = 实际。网页上是整段时间的长时间轴。在 MuJoCo 窗口里按键切换：
    6 TCP 位置   7 TCP 姿态   8 关节角   9 关节力矩   再按一次同一个键 = 隐藏

右侧面板（关节 / 控制滑条）默认收起，Shift+Tab 打开。
拖动目标：双击黄色小球选中它 → Ctrl + 右键拖 = 平移，Ctrl + 左键拖 = 旋转。
推机器人：双击某个连杆 → Ctrl + 右键拖。
"""
import argparse
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

import controllers
import scenarios
from common import CONTROL_DT, JOINT_NAMES, TaskTarget, rot_error
from controllers import load_params, make_controller
from robot_model import TCP_SITE
from runner import start_posture, tick
from sim_backend import SimBackend, SimConfig
from ui.viewer_plots import PAGES, PlotPanel

LIVE_PORT = 8781
# 不给 --params（网页上选「默认参数」）时用的参数文件：qp / qp_cpp 用调好的 qp_v3，其他 controller 用代码里的 DEFAULTS
DEFAULT_PARAMS = {"qp": "results/tuned/qp_v3.json", "qp_cpp": "results/tuned/qp_v3.json"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--controller", default="qp_cpp")
    ap.add_argument("--params", help="tune.py 输出的 json")
    ap.add_argument("-s", "--scenario", help=f"播放场景：{', '.join(scenarios.ALL)}；不给就是拖动模式")
    ap.add_argument("--loop", action="store_true", help="场景播完从头再来")
    ap.add_argument("--mount", default="0", choices=("0", "90"))
    ap.add_argument("--tool", default="none", choices=tuple(TCP_SITE))
    ap.add_argument("--sim", nargs="*", default=[], help="SimConfig 字段覆盖，例如 delay_steps=3")
    ap.add_argument("--duration", type=float, help="总共仿真这么多秒后自动退出（循环播放也算在内；不给就一直跑到关窗口）")
    ap.add_argument("--plot", default="6", choices=(*PAGES, "off"),
                    help="MuJoCo 窗口里一开始显示哪页曲线：6 TCP 位置 | 7 TCP 姿态 | 8 关节角 | 9 关节力矩 | off")
    ap.add_argument("--live", type=int, default=LIVE_PORT, metavar="PORT", help="给网页用的实时通道端口")
    ap.add_argument("--no-live", action="store_true", help="不开实时通道")
    args = ap.parse_args()

    cfg = SimConfig().override(mount=args.mount, tool=args.tool, **dict(kv.split("=", 1) for kv in args.sim))
    backend = SimBackend(cfg, target_marker=True)
    m, d = backend.model, backend.data
    mocap = m.body("target").mocapid[0]
    st = State(args, cfg)                                 # 当前的 controller / 场景，网页可以随时换
    st.load_controller(args.controller, args.params)
    st.load_scenario(args.scenario, args.loop)
    panel = PlotPanel(backend.tau_max, st.R0, page=None if args.plot == "off" else args.plot)

    live = None
    if not args.no_live:
        try:
            from ui.live import LiveServer
            live = LiveServer(args.live, info=dict(
                mount=cfg.mount, sim=dict(kv.split("=", 1) for kv in args.sim), joints=list(JOINT_NAMES),
                tau_max=backend.tau_max, q_lo=m.jnt_range[:9, 0], q_hi=m.jnt_range[:9, 1]))
        except OSError as e:
            print(f"实时通道开不了（端口 {args.live}：{e}），网页看不到这次的数据。是不是已经开着另一个 run.py？")

    def restart(kind):
        """plant 回到起始姿态、controller 清空内部状态。kind：start | switch | reset | loop。

        起始姿态 = controller 自己的平衡姿态（TCP 在 home 的位姿上、null-space 收敛之后；qp_v3 的 k_man 会把
        wrist 从 J8 = 0 挪开）。posture 目标就是 home 的 controller 起始姿态就是 home。

        时间轴不清空：横轴 T 是窗口打开以来的总时间，一直往前走。
        switch / reset 开始新的一"段"（run + 1，网页按段统计成绩）；loop 只是同一段的下一圈。
        """
        backend.reset(st.q0)
        st.ctrl.q_ref = None
        d.mocap_pos[mocap] = st.p0
        d.mocap_quat[mocap] = _quat(st.R0)
        if kind == "loop":
            st.lap += 1
        else:
            st.run, st.lap = st.run + 1, 0
        st.add_event(kind)
        st.k, st.wall0, st.sim0, st.last_print = 0, time.perf_counter(), d.time, -1.0
        panel.header = st.describe()
        if live:
            live.set_info(**st.info())
        if kind != "loop":
            print(f"▶ {st.describe()}")

    def handle(cmd):
        try:
            if cmd["action"] == "switch":
                st.load_controller(controllers.check_name(str(cmd.get("controller", ""))),
                                   controllers.check_params_path(cmd.get("params") or None))
            if cmd["action"] in ("switch", "scenario") and "scenario" in cmd:
                name = cmd.get("scenario") or None
                if name and name not in scenarios.ALL:
                    raise ValueError(f"未知场景 {name}")
                st.load_scenario(name, bool(cmd.get("loop", True)))
            st.error = ""
        except Exception as e:                            # noqa: BLE001  报给网页，仿真继续用原来的 controller
            st.error = f"{type(e).__name__}: {e}"
            print(f"✗ {st.error}")
            if live:
                live.set_info(error=st.error)
            return
        restart("reset" if cmd["action"] == "reset" else "switch")

    restart("start")
    try:
        viewer_ctx = mujoco.viewer.launch_passive(m, d, key_callback=panel.on_key, show_right_ui=False)
    except RuntimeError as e:
        raise SystemExit(f"{e}\n→ macOS 上请用 mjpython run.py ...") from None

    with viewer_ctx as viewer:
        viewer.opt.sitegroup[4] = 1                       # 显示 TCP site
        comp = []
        while viewer.is_running() and (args.duration is None or st.T < args.duration):
            frame = time.perf_counter()
            for cmd in live.pop_commands() if live else ():
                with viewer.lock():
                    handle(cmd)
            sc, ctrl = st.sc, st.ctrl
            while d.time - st.sim0 < time.perf_counter() - st.wall0:    # 物理和控制都按 1 kHz 追上墙钟
                if sc:
                    if st.k >= sc.N:
                        if not st.loop:
                            st.k = sc.N - 1
                        else:
                            restart("loop")
                    target = sc.target(st.k)
                    d.mocap_pos[mocap], d.mocap_quat[mocap] = target.pos, _quat(target.rot)
                    force = sc.force[min(st.k, sc.N - 1)]
                else:
                    R = np.zeros(9)
                    mujoco.mju_quat2Mat(R, d.mocap_quat[mocap])
                    target, force = TaskTarget.static(d.mocap_pos[mocap].copy(), R.reshape(3, 3)), None
                state, cmd = tick(backend, ctrl, target, force)
                comp.append(ctrl.compute_us)
                if st.ticks % 10 == 0:                                  # 曲线 100 Hz 就够
                    x, R = backend.tcp_pose()
                    torque_mode = cmd.mode == "torque"
                    panel.record(st.T, target, x, R, ctrl.q_ref, d.qpos, backend.tau_cmd, d.actuator_force, torque_mode)
                    if live:
                        _push_live(live, st, backend, ctrl, target, x, R, cmd)
                st.k += 1
                st.ticks += 1
                if time.perf_counter() - frame > 0.05:                  # controller 太慢就别卡死画面
                    st.wall0 += time.perf_counter() - frame - 0.05
                    break
            viewer.sync()
            figs = panel.figures(viewer.viewport)
            viewer.set_figures(figs) if figs else viewer.clear_figures()
            viewer.set_texts(panel.texts())
            if d.time - st.last_print >= 1.0 and comp:
                x, R = backend.tcp_pose()
                e_p = np.linalg.norm(target.pos - x) * 1e3
                e_o = np.rad2deg(np.linalg.norm(rot_error(target.rot, R)))
                print(f"t={d.time:6.1f}s  TCP 误差 {e_p:6.2f} mm  {e_o:5.2f}°  "
                      f"wrist q = {np.rad2deg(d.qpos[7]):6.1f}°, {np.rad2deg(d.qpos[8]):6.1f}°  "
                      f"controller {np.mean(comp):5.0f} µs/tick")
                comp, st.last_print = [], d.time
            time.sleep(max(0.0, 1 / 60 - (time.perf_counter() - frame)))
    if live:
        live.close()


class State:
    """现在用的是哪个 controller、哪个场景。网页发命令时整体替换。"""

    def __init__(self, args, cfg):
        self.cfg, self.run, self.lap, self.error = cfg, 0, 0, ""
        self.ctrl = self.sc = None
        self.k, self.wall0, self.sim0, self.last_print = 0, 0.0, 0.0, -1.0
        self.ticks = 0                  # 窗口打开以来的控制周期数（不随循环 / 切换归零）
        self.events = []                # [{T, kind, run, text}]：开始 / 切换 / 从头开始 / 下一圈，网页画成竖线

    @property
    def T(self):
        """窗口打开以来的总时间 (s)，网页和 MuJoCo 窗口里曲线的横轴。"""
        return self.ticks * CONTROL_DT

    def add_event(self, kind):
        label = f"{self.name}（{self.params or '默认参数'}）· {self.scen or '拖动模式'}"
        text = {"start": f"开始：{label}", "switch": f"切换：{label}", "reset": f"从头开始：{label}",
                "loop": f"第 {self.lap + 1} 圈"}[kind]
        self.events.append(dict(T=round(self.T, 3), kind=kind, run=self.run, text=text,
                                controller=self.name, params=self.params or "", scenario=self.scen or ""))
        if len(self.events) > 300:                        # 只留最近的（loop 事件最多）
            del self.events[:len(self.events) - 300]

    def load_controller(self, name, params):
        params = params or DEFAULT_PARAMS.get(name)
        path = params
        if params and not Path(params).exists():                    # 相对路径：当前目录找不到就按 repo 根目录找
            path = Path(__file__).resolve().parent / params
        self.ctrl = make_controller(name, self.cfg.mount, self.cfg.tool, load_params(path), tcp_site=self.cfg.tcp or None)
        self.name, self.params = name, params
        self.p0, self.R0 = self.ctrl.fk(self.ctrl.q_rest)
        self.q0 = start_posture(self.ctrl, self.p0, self.R0)        # None = home
        if self.q0 is not None:
            print("起始姿态（controller 的平衡姿态，deg）：" + " ".join(f"{x:.1f}" for x in np.rad2deg(self.q0)))

    def load_scenario(self, name, loop):
        self.sc = scenarios.build(name, self.p0, self.R0) if name else None
        self.scen, self.loop = name, loop

    def describe(self):
        return (f"controller {self.name}" + (f" ({self.params})" if self.params else " (default params)") +
                f"   scenario {self.scen or 'drag the yellow target'}")

    def info(self):
        return dict(controller=self.name, controller_file=controllers.controller_file(self.name),
                    params=self.params or "", param_values=self.ctrl.p, scenario=self.scen or "", loop=self.loop,
                    run=self.run, lap=self.lap, error=self.error, p0=self.p0, events=self.events)


def _push_live(live, st, backend, ctrl, target, x, R, cmd):
    """每 10 ms 一行，单位和 benchmark 的 series.npz 一样（网页用同一套画图代码）。"""
    d = backend.data
    dq = ctrl.q_ref - d.qpos
    Jp = ctrl.J[:3]
    live.push(run=st.run, lap=st.lap, T=st.T, t=d.time - st.sim0,
              x=x, x_tgt=target.pos,
              r=np.rad2deg(rot_error(R, st.R0)), r_tgt=np.rad2deg(rot_error(target.rot, st.R0)),
              pos=np.linalg.norm(target.pos - x) * 1e3, ori=np.rad2deg(np.linalg.norm(rot_error(target.rot, R))),
              ik=np.linalg.norm(target.pos - ctrl.x) * 1e3,
              arm=np.linalg.norm(Jp[:, :7] @ dq[:7]) * 1e3, wrist=np.linalg.norm(Jp[:, 7:] @ dq[7:]) * 1e3,
              q=d.qpos, q_cmd=ctrl.q_ref, tau=d.actuator_force, tau_cmd=backend.tau_cmd,
              comp=ctrl.compute_us, torque_mode=cmd.mode == "torque")


def _quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R).ravel())
    return q


if __name__ == "__main__":
    main()
