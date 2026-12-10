"""
A2a：自己写的 QP 版 differential IK（求解器 daqp，通过 qpsolvers 调用）。每个 tick 解两个 QP：

  第 1 个 QP（TCP task）：
    min_dq   ‖J·dq − v‖²_Wx + λ²‖dq‖²_Wq + w_post‖dq − k_post(q_post − q)‖²
    s.t.     lb ≤ dq ≤ ub
    λ 是自适应阻尼（和 DLS 同一个规则）：σ_min = J·W^½ 的最小奇异值（W = Wq⁻¹，静态权重），
    σ_min < sigma_eps 时 λ² = lam² + (1 − (σ_min/sigma_eps)²)·lam_max²。离奇异越近阻尼越大，
    TCP 误差换关节速度不爆；离得远时就是固定的 lam

  第 2 个 QP（null-space task，严格优先级，null=1 时才解）：
    min_dq   ‖dq − dq_null‖²_Wn + ‖dq − dq_prev‖²_A
    s.t.     J·dq = J·dq₁          ← TCP 速度和第 1 个 QP 的结果完全一样：null-space task 不影响 TCP
             ∇ℓᵀdq ≥ min(∇ℓᵀdq₁, −man_alpha·(ℓ − ℓ_min))     ← manipulability barrier（man_alpha > 0 时）
             lb ≤ dq ≤ ub
    dq_null = posture（慢慢回 q_post，防止循环漂移）+ joint-limit avoidance（离限位近了往回推）
              + k_man·∇ℓ（往 manipulability 大的方向走，k_man > 0 时）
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

  manipulability（奇异处理用）：ℓ = ½ log det(J W Jᵀ) = Σ log σ_k，W = Wq⁻¹（静态权重）。
    ℓ → −∞ 就是奇异。barrier 是 control barrier function：ℓ 下降的速度不能超过 man_alpha·(ℓ − ℓ_min)，
    ℓ_min = ℓ(home) + log(man_ratio)，所以 ℓ 不会掉到 ℓ_min 以下——前提是 null space 里有办法（第 2 个 QP
    不能改 TCP 速度）。没办法的时候（例如 TCP 目标本身就在 workspace 边上）右边取 ∇ℓᵀdq₁，约束退化成
    "不比第 1 个 QP 更差"，QP 永远可行，剩下的交给自适应阻尼。
    ∇ℓ 是解析的：∂ℓ/∂q_i = ⟨∂J/∂q_i, M⁻¹ J W⟩，串联转动关节的 ∂J/∂q_i 可以只用 J 的列算（manipulability()）。
    为什么要它：home 姿态 J8 = 0 时 J7 ∥ J9（wrist singular alignment），而沿 J8 方向 home 恰好是 ℓ 的谷底；
    posture 一直把机器人往谷底拉。rest_pitch 可以把 posture 目标里的 J8 挪开（q_post = home，只改 J8）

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
                # 奇异处理
                "lam_max": 0.1, "sigma_eps": 0.05,   # 自适应阻尼（和 DLS 同名同规则；lam_max = 0 关掉）
                "man_alpha": 0.0,               # 1/s，manipulability barrier 的速率（0 = 关）
                "man_ratio": 0.5,               # ℓ_min = ℓ(home) + log(man_ratio)：σ 的乘积不低于 home 的这个比例
                "k_man": 0.0,                   # null-space 里 +k_man·∇ℓ（0 = 关）
                "rest_pitch": 0.0,              # deg，posture 目标里 J8 的角度（home 是 0 = wrist singular alignment）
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
        self.q_post = self.q_rest.copy()                # posture 目标
        self.q_post[7] = np.deg2rad(p["rest_pitch"])
        self.W_man = 1.0 / self.weights()[1]            # manipulability 的关节权重 W = Wq⁻¹（静态）
        d = self.data
        d.qpos[:] = self.q_rest
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)
        mujoco.mj_jacSite(self.model, d, self.jacp, self.jacr, self.site)
        self.ell_min = self.manipulability(np.vstack([self.jacp, self.jacr]))[0] + np.log(p["man_ratio"])
        self.sing = p["lam_max"] > 0 or p["man_alpha"] > 0 or p["k_man"] != 0
        self.sigma_min = self.ell = np.nan              # 上一个 tick 的值（只在奇异处理打开时算）
        self.lam2 = p["lam"] ** 2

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
        return p["k_null_post"] * self.post_mask * (self.q_post - q) + push, s

    def manipulability(self, J):
        """返回 (ℓ, σ_min, ∇ℓ)。ℓ = ½ log det(M)，M = J W Jᵀ（6×6），σ_min² = M 的最小特征值。

        ∂ℓ/∂q_i = ⟨∂J/∂q_i, G⟩，G = M⁻¹ J W。J 的第 j 列 = [a_j; z_j]（a_j = z_j × (p − p_j)），对串联转动关节：
          i ≤ j：∂J_j/∂q_i = [z_i × a_j; z_i × z_j]   → 贡献 z_i · (a_j × g_j + z_j × h_j)
          i > j：∂J_j/∂q_i = [z_j × a_i; 0]           → 贡献 a_i · (g_j × z_j)
        （G 的第 j 列 = [g_j; h_j]）。两类分别是后缀和、前缀和，O(n)。
        """
        JW = J * self.W_man
        ev, V = np.linalg.eigh(JW @ J.T)
        ev = np.maximum(ev, 1e-300)
        G = (V / ev) @ V.T @ JW
        a, z, g, h = J[:3].T, J[3:].T, G[:3].T, G[3:].T
        S = np.cumsum((np.cross(a, g) + np.cross(z, h))[::-1], axis=0)[::-1]      # S_i = Σ_{j≥i}
        T = np.vstack([np.zeros(3), np.cumsum(np.cross(g, z), axis=0)[:-1]])      # T_i = Σ_{j<i}
        return 0.5 * np.log(ev).sum(), np.sqrt(ev[0]), (z * S).sum(1) + (a * T).sum(1)

    # ------------------------------------------------------------------ 每个 tick
    def solve(self, J, v, q):
        p = self.p
        Wx, _ = self.weights()
        Wq = self.soft_weights()
        n = len(q)
        lb, ub = self.bounds(q)

        # 奇异处理要的 ℓ、σ_min、∇ℓ（都关掉时不算）+ 自适应阻尼
        lam2 = p["lam"] ** 2
        if self.sing:
            ell, smin, grad = self.manipulability(J)
            self.ell, self.sigma_min = ell, smin
            if smin < p["sigma_eps"]:
                lam2 += (1 - (smin / p["sigma_eps"]) ** 2) * p["lam_max"] ** 2
        self.lam2 = lam2

        # 第 1 个 QP：TCP task
        P = J.T @ (Wx[:, None] * J) + lam2 * np.diag(Wq) + p["w_post"] * np.eye(n)
        c = -(J.T @ (Wx * v) + p["w_post"] * p["k_post"] * (self.q_post - q))
        dq = qpsolvers.solve_qp(P, c, lb=lb, ub=ub, solver="daqp")
        if dq is None:                             # 理论上不会发生（只有盒约束，总是可行）；兜底用无约束解
            self.n_fail += 1
            dq = np.clip(np.linalg.solve(P, -c), lb, ub)
        if p["null"] <= 0:
            return dq

        # 第 2 个 QP：null-space task。J·dq 固定为第 1 个 QP 的结果，在剩下的 3 个自由度里往 dq_null 靠
        dq_null, s = self.null_target(q)
        if p["k_man"] != 0:
            dq_null = dq_null + p["k_man"] * grad
        G = h = None
        if p["man_alpha"] > 0:                                # −∇ℓᵀdq ≤ max(−∇ℓᵀdq₁, α(ℓ − ℓ_min))：dq₁ 总是可行
            G = -grad[None, :]
            h = np.array([max(-grad @ dq, p["man_alpha"] * (ell - self.ell_min))])
        Wn = Wq * (1 + p["lim_weight"] * s * s)
        mujoco.mj_fullM(self.model, self.data, self.M)       # base.update() 刚在 q_ref 上做过 mj_forward
        Mii = np.diag(self.M)[:n]
        A = p["T_smooth"] / self.dt * Mii / Mii.max()
        dq2 = qpsolvers.solve_qp(np.diag(Wn + A), -(Wn * dq_null + A * self.dq_prev), G=G, h=h, A=J, b=J @ dq,
                                 lb=lb, ub=ub, solver="daqp")
        if dq2 is None:
            self.n_fail_null += 1
            return dq
        return dq2
