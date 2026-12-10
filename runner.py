"""
主循环的一个 tick，以及不开窗口跑完一个场景（benchmark / tune 用）。

真机上的 RT 循环长这样，仿真和真机只差 backend：
    while running:                      # 1 kHz
        state = backend.read_state()
        cmd   = controller.update(state, target(t))
        backend.send_command(cmd)
        backend.step()                  # 仿真：推进 1 ms；真机：等下一个 RT tick
"""
import numpy as np

from common import NJ, JointState, TaskTarget
from controllers.base import JOINT_VMAX
from scenarios import Scenario
from sim_backend import SimBackend


def tick(backend, controller, target, force=None):
    if force is not None:
        backend.set_force(force)
    state = backend.read_state()
    cmd = controller.update(state, target)
    backend.send_command(cmd)
    backend.step()
    return state, cmd


def start_posture(ctrl, p0, R0, T_max=30.0, v_tol=1e-5, tol=1e-3):
    """controller 自己的起始姿态：TCP 停在 home 的位姿，让 null-space 运动收敛（只算 controller，不跑 plant），
    直到关节速度 < v_tol (rad/s)，最多 T_max 秒。posture 目标不是 home 的 controller（qp 的 rest_pitch、k_man）
    要这样：否则它会在场景开始后才往自己的姿态迁移（k_man ≈ 1 时要 ~10 s），评价的是迁移而不是跟踪。
    真机上也是先移到起始姿态再开始。姿态变化 < tol (rad) 时返回 None（还从 home 开始）。"""
    if not hasattr(ctrl, "q_post"):
        return None
    ctrl.reset(ctrl.q_rest)
    target = TaskTarget.static(p0, R0)
    z = np.zeros(len(ctrl.q_rest))
    for k in range(int(round(T_max / ctrl.dt))):
        ctrl.update(JointState(k * ctrl.dt, ctrl.q_ref, z, z), target)
        if k > 100 and np.max(np.abs(ctrl.dq_prev)) < v_tol:
            break
    q0 = ctrl.q_ref.copy()
    ctrl.q_ref = None                                  # 第一个 tick 用测量值（= q0）重新开始
    return None if np.max(np.abs(q0 - ctrl.q_rest)) < tol else q0


def run_episode(controller, backend: SimBackend, sc: Scenario) -> dict:
    """跑完一个场景，返回 log（每个 tick 一行）。"""
    N = sc.N
    log = {k: np.zeros((N, NJ)) for k in ("q", "dq", "q_cmd", "dq_cmd", "tau", "tau_cmd")}
    log.update({k: np.zeros((N, 3)) for k in ("x", "x_ref")})
    log.update({k: np.zeros((N, 3, 3)) for k in ("R", "R_ref")})
    log["J"] = np.zeros((N, 6, NJ))
    log["comp_us"] = np.zeros(N)
    for k in range(N):
        tick(backend, controller, sc.target(k), sc.force[k])
        d = backend.data
        log["q"][k], log["dq"][k] = d.qpos, d.qvel
        log["q_cmd"][k], log["dq_cmd"][k] = controller.q_ref, controller.dq_prev
        log["tau"][k], log["tau_cmd"][k] = d.ctrl, backend.tau_cmd
        log["x"][k], log["R"][k] = backend.tcp_pose()
        log["x_ref"][k], log["R_ref"][k] = controller.x, controller.R      # 名义模型上 FK(q_ref)
        log["J"][k] = controller.J
        log["comp_us"][k] = controller.compute_us
        if not np.all(np.isfinite(d.qpos)):
            for v in log.values():
                v[k:] = np.nan
            break
    log["t"] = np.arange(N) * 1e-3
    log["x_tgt"], log["R_tgt"] = sc.pos, sc.rot
    log["tau_max"] = backend.tau_max
    log["q_lo"], log["q_hi"] = backend.model.jnt_range[:, 0].copy(), backend.model.jnt_range[:, 1].copy()
    log["vmax"] = np.asarray(getattr(controller, "vmax", JOINT_VMAX), float)
    return log
