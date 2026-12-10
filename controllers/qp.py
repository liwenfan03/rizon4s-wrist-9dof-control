"""
A2a：自己写的 QP 版 differential IK（求解器 daqp，通过 qpsolvers 调用）。每个 tick 解两个 QP：

  第 1 个 QP（TCP task）：
    min_dq   ‖J·dq − v‖²_Wx + λ²‖dq‖²_Wq + w_post‖dq − k_post(q_rest − q)‖²
    s.t.     lb ≤ dq ≤ ub

  第 2 个 QP（null-space task，严格优先级，null=1 时才解）：
    min_dq   ‖dq − dq_null‖²_Wn + ‖dq − dq_prev‖²_A
    s.t.     J·dq = J·dq₁          ← TCP 速度和第 1 个 QP 的结果完全一样：null-space task 不影响 TCP
             lb ≤ dq ≤ ub
    dq_null = posture（慢慢回 home，防止循环漂移）+ joint-limit avoidance（离限位近了往回推）
    Wn      = Wq × (1 + lim_weight·s²)，s = 进入 limit avoidance 区域的程度：靠近限位的关节，推回去的优先级压过 posture
    A       = smoothing：A_i = (T_smooth / dt) · M_ii / max(M_ii)。null-space 运动像一阶低通（时间常数 ≈ T_smooth），
              惯量大的 arm 关节最平滑。为什么要它：J8 = 0 时 J7 和 J9 平行（wrist singularity），wrist 没法绕 y 轴转；
              J8 一离开 0，solver 会很快把运动换到 wrist 上，顺带 J1 / J3 / J5 猛加速（~1000°/s²），Flexiv 跟不上 → servo error 峰值

  joint cost weight Wq（谁动起来"贵"）= 基本权重（arm 1，wrist w_wrist）× soft velocity limit 系数：
    关节速度超过 velocity limit 的 vsoft_lo（60%）以后，这个关节的 cost weight 平滑地加大，
    到 vsoft_hi（95%）时 × vsoft_gain（20）→ solver 提前、逐渐把运动分给别的关节，
    而不是等它撞到 100% 才突然整个换一种解法（S4 / S5 里 7–9 mm 误差峰值的来源）。

  [lb, ub] 是每个关节下面三个区间的交集：
    位置：离限位越近，朝限位方向允许的速度越小   (q_lo + m − q)/T_brake ≤ dq ≤ (q_hi − m − q)/T_brake
    速度：|dq| ≤ v_max
    加速度：|dq − dq_prev| ≤ a_max·dt                （命令更平滑；和位置约束冲突时让位）
  q_lo / q_hi 是 IK 的 joint limit（wrist 比 MJCF 窄，见 base.py 的 wrist_lim_pitch / wrist_lim_roll）。

和 DLS 的区别：
  * 限位是硬约束。一个关节到头了，求解器自动把运动分给其他关节（只要冗余够）；DLS 只能靠 null space "推"。
  * null-space task 用第 2 个 QP 做严格优先级（不是加权）：w_post 那种加权 posture 会和 TCP task 抢，
    w_post = 1e-3 时跟踪误差会变成 2–3 mm，所以默认 0，留着只是为了兼容旧的参数文件。
  * 没有闭式解，每个 tick 迭代求解（daqp 对 9 个变量很快）。移植到 C++ 时可以直接用 daqp 的 C 库。
"""
import mujoco
import numpy as np
import qpsolvers

from controllers.base import IKController


class Controller(IKController):
    name = "qp"
    DEFAULTS = {**IKController.DEFAULTS,
                "w_post": 0.0,                  # 旧的加权 posture（会和 TCP task 抢，默认关）
                "T_brake": 0.2,                 # s，限位"刹车"时间常数
                "a_max_arm": 20.0, "a_max_wrist": 60.0,   # 关节加速度上限 rad/s²
                # soft velocity limit（关节速度 / velocity limit 超过 vsoft_lo 后 cost weight 逐渐加大）
                "vsoft_lo": 0.6, "vsoft_hi": 0.95, "vsoft_gain": 20.0,
                # null-space task（第 2 个 QP）
                "null": 1.0,                    # 1 = 解第 2 个 QP；0 = 旧行为（只有 TCP task）
                "k_null_post": 0.5,             # 1/s，posture：关节慢慢回 home（arm）
                "post_wrist": 1.0,              # wrist 的 posture 系数（0 = wrist 不回 home；实测要 1，否则循环漂移 4°）
                "k_lim": 1.0,                   # 1/s，joint-limit avoidance 的强度
                "lim_act": 0.5,                 # 关节离中心超过可用半行程的这个比例后才开始往回推
                "lim_weight": 50.0,             # 靠近限位时这个关节在第 2 个 QP 里的 cost weight 最多 × (1 + lim_weight)
                "T_smooth": 0.05,               # s，null-space 运动的平滑时间常数（按惯量分配，0 = 不平滑）
                }

    def setup(self):
        p = self.p
        self.amax = np.r_[np.full(7, p["a_max_arm"]), np.full(2, p["a_max_wrist"])]
        self.n_fail = 0                 # 第 1 个 QP 失败次数
        self.n_fail_null = 0            # 第 2 个 QP 失败次数（失败时用第 1 个 QP 的结果）
        self.q_mid = (self.q_lo + self.q_hi) / 2
        self.q_half = (self.q_hi - self.q_lo) / 2
        self.post_mask = np.r_[np.ones(7), np.full(2, p["post_wrist"])]
        self.M = np.zeros((self.model.nv, self.model.nv))

    # ------------------------------------------------------------------ cost weight / 约束 / null-space 目标
    def soft_weights(self):
        """Wq × soft velocity limit 系数。用上一个 tick 的关节速度（1 ms 前）判断离 velocity limit 多近。"""
        p = self.p
        _, Wq = self.weights()
        r = np.abs(self.dq_prev) / self.vmax
        s = np.clip((r - p["vsoft_lo"]) / max(p["vsoft_hi"] - p["vsoft_lo"], 1e-6), 0.0, 1.0)
        s = s * s * (3 - 2 * s)                         # smoothstep：两端斜率为 0，cost weight 不会突变
        return Wq * (1 + (p["vsoft_gain"] - 1) * s)

    def bounds(self, q):
        p = self.p
        lb_pv = np.maximum((self.q_lo + p["margin"] - q) / p["T_brake"], -self.vmax)
        ub_pv = np.minimum((self.q_hi - p["margin"] - q) / p["T_brake"], self.vmax)
        lb = np.maximum(lb_pv, self.dq_prev - self.amax * self.dt)
        ub = np.minimum(ub_pv, self.dq_prev + self.amax * self.dt)
        bad = lb > ub                                   # 加速度约束和位置/速度约束冲突 → 加速度让位
        lb[bad], ub[bad] = lb_pv[bad], ub_pv[bad]
        return lb, ub

    def null_target(self, q):
        """null space 里想要的关节速度：posture + joint-limit avoidance。返回 (dq_null, s)。

        limit avoidance：u = 关节离中心多远（−1 … 1，±1 = IK 的 joint limit）。|u| < lim_act 时不推（s = 0）；
        超过以后 s 从 0 涨到 1，推回中心的速度 = k_lim · 半行程 · s²，越靠近限位推得越用力。
        """
        p = self.p
        u = (q - self.q_mid) / self.q_half
        s = np.clip((np.abs(u) - p["lim_act"]) / (1 - p["lim_act"]), 0.0, 1.0)
        push = -np.sign(u) * self.q_half * s * s * p["k_lim"]
        return p["k_null_post"] * self.post_mask * (self.q_rest - q) + push, s

    # ------------------------------------------------------------------ 每个 tick
    def solve(self, J, v, q):
        p = self.p
        Wx, _ = self.weights()
        Wq = self.soft_weights()
        n = len(q)
        lb, ub = self.bounds(q)

        # 第 1 个 QP：TCP task
        P = J.T @ (Wx[:, None] * J) + p["lam"] ** 2 * np.diag(Wq) + p["w_post"] * np.eye(n)
        c = -(J.T @ (Wx * v) + p["w_post"] * p["k_post"] * (self.q_rest - q))
        dq = qpsolvers.solve_qp(P, c, lb=lb, ub=ub, solver="daqp")
        if dq is None:                             # 理论上不会发生（只有盒约束，总是可行）；兜底用无约束解
            self.n_fail += 1
            dq = np.clip(np.linalg.solve(P, -c), lb, ub)
        if p["null"] <= 0:
            return dq

        # 第 2 个 QP：null-space task。J·dq 固定为第 1 个 QP 的结果，在剩下的 3 个自由度里往 dq_null 靠
        dq_null, s = self.null_target(q)
        Wn = Wq * (1 + p["lim_weight"] * s * s)
        mujoco.mj_fullM(self.model, self.data, self.M)       # base.update() 刚在 q_ref 上做过 mj_forward
        Mii = np.diag(self.M)[:n]
        A = p["T_smooth"] / self.dt * Mii / Mii.max()
        dq2 = qpsolvers.solve_qp(np.diag(Wn + A), -(Wn * dq_null + A * self.dq_prev), A=J, b=J @ dq,
                                 lb=lb, ub=ub, solver="daqp")
        if dq2 is None:
            self.n_fail_null += 1
            return dq
        return dq2
