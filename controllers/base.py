"""
所有 IK controller 的公共部分（dls.py / qp.py / mink_ik.py 都继承它，只重写 solve()）。

每个 1 kHz tick:
  1. 在 q_ref（参考关节角）上用 controller 自己的名义模型算 FK、雅可比 J (6×9)、重力 g
  2. 期望 TCP 速度  v = v_ff + K·e        e = [位置误差; 姿态误差]（world 系），|v| 限幅
  3. dq = self.solve(J, v, q_ref)          ← 子类只做这一步：把 6 维 v 分配给 9 个关节（权重都在这里）
  4. 关节速度限幅（等比例缩放，方向不变）→ q_ref += dq·dt → 限位裁剪
  5. 输出 JointCommand(q_ref, dq, g)

为什么积分 q_ref 而不是用测量值 q：位置 / 阻抗控制的机器人要平滑的参考轨迹；测量值有噪声、有跟踪滞后，
拿来积分会和底层阻抗环"打架"。代价是底层的静差（摩擦、重力误差）IK 看不到，要靠 τ_ff 和摩擦前馈在底层消掉。
评价体系里把误差拆成"IK 误差"和"伺服误差"两部分，就是为了看清这一点。
"""
import time

import mujoco
import numpy as np

from common import CONTROL_DT, NJ, JointCommand, JointState, TaskTarget, rot_error

# 关节速度上限 rad/s（估计值；真机按 Flexiv 手册和电机规格改）
JOINT_VMAX = np.array([2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 6.0, 6.0])


class IKController:
    name = "base"
    DEFAULTS = dict(
        K_pos=20.0, K_ori=20.0,     # 1/s，任务误差增益（误差的时间常数 = 1/K）
        v_max=0.5, w_max=3.0,       # TCP 速度限幅 m/s、rad/s（大阶跃时不会一下冲出去）
        a_max=4.0, alpha_max=30.0,  # TCP 加速度限幅 m/s²、rad/s²：速度不能跳变，否则底层阻抗的 D·Δdq 会产生力矩尖峰
        w_pos=1.0, w_ori=0.1,       # 任务权重 W_x：位置 vs 姿态。姿态误差单位是 rad、位置是 m，w_ori 也起单位换算的作用
        w_wrist=1.0,                # 关节代价 W_q：wrist 相对 arm（arm = 1）。越小 → wrist 越愿意动
        lam=0.02,                   # 阻尼 λ
        k_post=1.0,                 # 1/s，posture：把关节慢慢拉回 q_rest（只用冗余自由度，不影响 TCP）
        margin=0.05,                # rad，关节限位的安全余量
        wrist_lim_pitch=80.0,       # deg，IK 用的 J8 joint limit ±（硬件 ±90°，留 10° 防 oscillate 超限）
        wrist_lim_roll=170.0,       # deg，IK 用的 J9 joint limit ±（硬件 ±180°；S2 读数过 ±180° 会绕回去）
    )

    def __init__(self, model: mujoco.MjModel, tcp_site: str, params: dict | None = None, dt: float = CONTROL_DT):
        self.model = model                                   # controller 自己的名义模型（不是 plant）
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.data = mujoco.MjData(model)
        self.site = model.site(tcp_site).id
        self.tcp_site = tcp_site
        self.dt = dt
        self.p = {**self.DEFAULTS, **(params or {})}
        # IK 的 wrist joint limit 比 MJCF 窄：只改 controller 自己这份模型（MJCF 保持 generic，plant 不受影响）
        for j, key in ((7, "wrist_lim_pitch"), (8, "wrist_lim_roll")):
            lim = np.deg2rad(self.p[key])
            model.jnt_range[j] = np.clip(model.jnt_range[j], -lim, lim)
        self.q_lo, self.q_hi = model.jnt_range[:, 0].copy(), model.jnt_range[:, 1].copy()
        self.q_rest = model.key("home").qpos.copy()         # posture 目标：home 姿态
        self.vmax = JOINT_VMAX.copy()
        self.jacp, self.jacr = np.zeros((3, NJ)), np.zeros((3, NJ))
        self.q_ref = None
        self.setup()

    def setup(self):
        """子类在这里做一次性的准备（例如建 QP / mink 对象）。"""

    def reset(self, q):
        self.q_ref = np.array(q, float)
        self.dq_prev = np.zeros(NJ)
        self.v_prev = np.zeros(6)

    def fk(self, q):
        """在名义模型上算 TCP 位姿（不改 q_ref）。"""
        d = self.data
        d.qpos[:] = q
        mujoco.mj_kinematics(self.model, d)
        return d.site_xpos[self.site].copy(), d.site_xmat[self.site].reshape(3, 3).copy()

    # ------------------------------------------------------------------ 主循环每个 tick 调一次
    def update(self, state: JointState, target: TaskTarget) -> JointCommand:
        t0 = time.perf_counter()
        if self.q_ref is None:
            self.reset(state.q)
        p, m, d = self.p, self.model, self.data

        # 1. 名义模型：FK + 雅可比 + 重力（qvel = 0 时 qfrc_bias 就是重力）
        d.qpos[:] = self.q_ref
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.site)
        J = np.vstack([self.jacp, self.jacr])
        self.x = d.site_xpos[self.site].copy()
        self.R = d.site_xmat[self.site].reshape(3, 3).copy()

        # 2. 期望 TCP 速度
        e = np.r_[target.pos - self.x, rot_error(target.rot, self.R)]
        v_lin = target.vel + self._feedback(e[:3], p["K_pos"], p["v_max"], p["a_max"])
        v_ang = target.omega + self._feedback(e[3:], p["K_ori"], p["w_max"], p["alpha_max"])
        v_lin *= min(1.0, p["v_max"] / (np.linalg.norm(v_lin) + 1e-12))
        v_ang *= min(1.0, p["w_max"] / (np.linalg.norm(v_ang) + 1e-12))
        dv_lin, dv_ang = v_lin - self.v_prev[:3], v_ang - self.v_prev[3:]
        dv_lin *= min(1.0, p["a_max"] * self.dt / (np.linalg.norm(dv_lin) + 1e-12))
        dv_ang *= min(1.0, p["alpha_max"] * self.dt / (np.linalg.norm(dv_ang) + 1e-12))
        v = self.v_prev + np.r_[dv_lin, dv_ang]
        self.v_prev = v

        # 3. 子类：v (6) → dq (9)
        dq = self.solve(J, v, self.q_ref)

        # 4. 安全网：速度等比例缩放 + 限位裁剪（QP / mink 本来就满足，这里只是兜底）
        dq = dq * min(1.0, np.min(self.vmax / (np.abs(dq) + 1e-12)))
        q_new = np.clip(self.q_ref + dq * self.dt, self.q_lo + p["margin"], self.q_hi - p["margin"])
        dq = (q_new - self.q_ref) / self.dt
        self.q_ref, self.dq_prev = q_new, dq

        # 5. 命令；τ_ff = 全 9-DoF 模型的重力
        cmd = JointCommand(q_new.copy(), dq.copy(), d.qfrc_bias.copy())
        self.compute_us = (time.perf_counter() - t0) * 1e6
        self.J = J
        return cmd

    def solve(self, J: np.ndarray, v: np.ndarray, q: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _feedback(e, K, v_max, a_max):
        """误差反馈速度 K·e，大小不超过 v_max，也不超过 sqrt(a_max·|e|)：
        保证在加速度上限内来得及刹住，不会冲过目标（只用 K·e + 加速度限幅会超调）。"""
        n = np.linalg.norm(e)
        if n < 1e-12:
            return np.zeros(3)
        return e * (min(K * n, v_max, np.sqrt(a_max * n)) / n)

    # ------------------------------------------------------------------ 子类常用的权重矩阵
    def weights(self):
        """返回 W_x (6,) 和 W_q (9,) 的对角元。"""
        p = self.p
        Wx = np.r_[np.full(3, p["w_pos"]), np.full(3, p["w_ori"])]
        Wq = np.r_[np.ones(7), np.full(2, p["w_wrist"])]
        return Wx, Wq
