"""
B：OSC（Operational Space Control，操作空间控制，Khatib 1987）—— 动力学 controller，直接输出 9 个关节力矩。

和 DLS / QP / mink（kinematic：输出关节角，驱动器自己做 PD）的区别：
    kinematic   controller 算 q_ref → 驱动器内部 PD 跟踪 q_ref（反馈环在驱动器里，不经过通信）
    OSC         controller 用测量的 q、dq 和动力学模型直接算力矩 τ → 驱动器只执行力矩（反馈环在 PC 上，经过通信延迟）

每个 1 kHz tick:
  1. 任务参考轨迹 x_r, R_r, v_r, a_r：和 IK 完全相同的整形（v = v_ff + 有限速、有限加速度的误差反馈），
     所以两类 controller 跟踪的是同一条参考，比的只是"怎么跟"
  2. 在测量状态 (q, dq) 上用名义模型算：M(q)（含转子惯量估计）、h = C·dq + g、J、J̇·dq
  3. 任务空间：Λ = (J M⁻¹ Jᵀ + λ²I)⁻¹             （末端的等效质量 / 惯量，6×6）
              a* = a_r + Kp·e + Kd·(v_r − J·dq) − J̇·dq   e = [x_r − x; 姿态误差]，Kp = ωn²，Kd = 2ζωn
              τ_task = Jᵀ Λ a*
  4. 零空间（冗余 3 维）：J̄ = M⁻¹ Jᵀ Λ，N = I − Jᵀ J̄ᵀ（dynamically consistent：不干扰末端）
              τ_null = N · M · (ωn_null²(q_rest − q) − 2ζ_null ωn_null dq + 限位排斥)
  5. τ = τ_task + τ_null + h       → JointCommand(mode="torque")

参数的含义：
    wn_pos / wn_ori   任务空间闭环带宽 rad/s（相当于 kinematic 那边驱动器的刚度，但对 9 个关节统一）
    zeta              任务空间阻尼比
    wn_null           posture 的带宽（只在零空间起作用）
    lam               Λ 的阻尼：靠近奇异时防止 Λ 爆掉
    k_lim / lim_zone  限位排斥（rad/s²），进入行程两端 lim_zone 的区域后开始推。和 DLS 一样是软限位，不保证不越界

没有关节参考：log 里的 q_cmd 就是测量值 q，所以 benchmark 的"伺服误差"两列约等于 0，"IK 误差"一列是参考轨迹 x_r
相对目标的滞后，TCP 误差里剩下的部分就是力矩闭环的跟踪误差。
权重：OSC 用 M⁻¹ 分配冗余（越轻的关节动得越多），没有 w_wrist；这是教科书版本，没加任务权重和硬约束。
"""
import time

import mujoco
import numpy as np

from common import NJ, JointCommand, JointState, TaskTarget, rot_error, rotvec2mat
from controllers.base import IKController
from robot_model import ARMATURE_EST


class Controller(IKController):
    name = "osc"
    DEFAULTS = {**IKController.DEFAULTS,
                "wn_pos": 40.0, "wn_ori": 40.0, "zeta": 0.8,
                "wn_null": 5.0, "zeta_null": 1.0,
                "lam": 0.02,
                "k_lim": 50.0, "lim_zone": 0.15,
                "jdot": 1.0}                # 1 = 补 J̇·dq，0 = 不补

    def setup(self):
        m = self.model
        m.dof_armature[:] = ARMATURE_EST            # 名义转子惯量：M(q) 要用（重力和雅可比不受影响）
        self.M = np.zeros((NJ, NJ))
        self.JMinv = np.zeros((6, NJ))
        self.jdp, self.jdr = np.zeros((3, NJ)), np.zeros((3, NJ))
        self.body = m.site_bodyid[self.site]
        p = self.p
        wn = np.r_[np.full(3, p["wn_pos"]), np.full(3, p["wn_ori"])]
        self.Kp, self.Kd = wn ** 2, 2 * p["zeta"] * wn

    def reset(self, q):
        super().reset(q)
        self.x_r, self.R_r = self.fk(q)

    def update(self, state: JointState, target: TaskTarget) -> JointCommand:
        t0 = time.perf_counter()
        if self.q_ref is None:
            self.reset(state.q)
        p, m, d = self.p, self.model, self.data
        q, dq = state.q, state.dq

        # 1. 任务参考轨迹（和 IKController.update 第 2 步相同，只是围绕 x_r 而不是 FK(q_ref)）
        e_r = np.r_[target.pos - self.x_r, rot_error(target.rot, self.R_r)]
        v_lin = target.vel + self._feedback(e_r[:3], p["K_pos"], p["v_max"], p["a_max"])
        v_ang = target.omega + self._feedback(e_r[3:], p["K_ori"], p["w_max"], p["alpha_max"])
        v_lin *= min(1.0, p["v_max"] / (np.linalg.norm(v_lin) + 1e-12))
        v_ang *= min(1.0, p["w_max"] / (np.linalg.norm(v_ang) + 1e-12))
        dv_lin, dv_ang = v_lin - self.v_prev[:3], v_ang - self.v_prev[3:]
        dv_lin *= min(1.0, p["a_max"] * self.dt / (np.linalg.norm(dv_lin) + 1e-12))
        dv_ang *= min(1.0, p["alpha_max"] * self.dt / (np.linalg.norm(dv_ang) + 1e-12))
        v_r = self.v_prev + np.r_[dv_lin, dv_ang]
        a_r = (v_r - self.v_prev) / self.dt
        self.v_prev = v_r
        self.x_r = self.x_r + v_r[:3] * self.dt
        self.R_r = rotvec2mat(v_r[3:] * self.dt) @ self.R_r

        # 2. 测量状态上的动力学
        d.qpos[:], d.qvel[:] = q, dq
        mujoco.mj_forward(m, d)                      # qM（含 armature）、qLD 分解、qfrc_bias = C·dq + g
        mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.site)
        J = np.vstack([self.jacp, self.jacr])
        x, R = d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3)
        if p["jdot"]:
            mujoco.mj_jacDot(m, d, self.jdp, self.jdr, d.site_xpos[self.site], self.body)
            Jdot_dq = np.r_[self.jdp @ dq, self.jdr @ dq]
        else:
            Jdot_dq = np.zeros(6)

        # 3. 任务空间
        mujoco.mj_solveM(m, d, self.JMinv, J)        # 每行解 M·y = J_iᵀ → J·M⁻¹（M 对称）
        Lam = np.linalg.inv(J @ self.JMinv.T + p["lam"] ** 2 * np.eye(6))
        e = np.r_[self.x_r - x, rot_error(self.R_r, R)]
        a_star = a_r + self.Kp * e + self.Kd * (v_r - J @ dq) - Jdot_dq
        tau_task = J.T @ (Lam @ a_star)

        # 4. 零空间 posture + 限位排斥
        Jbar = self.JMinv.T @ Lam                    # M⁻¹ Jᵀ Λ（9×6）
        N = np.eye(NJ) - J.T @ Jbar.T
        rng = self.q_hi - self.q_lo
        zone = p["lim_zone"] * rng
        up = np.clip((q - (self.q_hi - zone)) / zone, 0, None)
        lo = np.clip(((self.q_lo + zone) - q) / zone, 0, None)
        wn0 = p["wn_null"]
        ddq0 = wn0 ** 2 * (self.q_rest - q) - 2 * p["zeta_null"] * wn0 * dq + p["k_lim"] * (lo ** 2 - up ** 2)
        mujoco.mj_fullM(m, d, self.M)
        tau_null = N @ (self.M @ ddq0)

        # 5. 总力矩
        tau = tau_task + tau_null + d.qfrc_bias
        dq_d = Jbar @ v_r                            # 参考速度对应的关节速度：给 wrist 摩擦前馈判断方向

        self.q_ref, self.dq_prev = q.copy(), dq_d    # 没有关节参考（见 docstring）
        self.x, self.R, self.J = self.x_r.copy(), self.R_r.copy(), J
        self.compute_us = (time.perf_counter() - t0) * 1e6
        return JointCommand(q.copy(), dq_d, tau, mode="torque")
