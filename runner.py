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

from common import NJ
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
    return log
