"""
A2a：自己写的 QP 版 differential IK（求解器 daqp，通过 qpsolvers 调用）。

    min_dq   ‖J·dq − v‖²_Wx + λ²‖dq‖²_Wq + w_post‖dq − k_post(q_rest − q)‖²
    s.t.     lb ≤ dq ≤ ub，其中每个关节的 [lb, ub] 是下面三个区间的交集：
               位置：离限位越近，朝限位方向允许的速度越小   (q_lo + m − q)/T_brake ≤ dq ≤ (q_hi − m − q)/T_brake
               速度：|dq| ≤ v_max
               加速度：|dq − dq_prev| ≤ a_max·dt                （命令更平滑；和位置约束冲突时让位）

和 DLS 的区别：
  * 限位是硬约束。一个关节到头了，求解器自动把运动分给其他关节（只要冗余够）；DLS 只能靠零空间"推"。
  * posture 是加权项（软优先级），不是零空间投影。w_post 很小，所以几乎只在冗余方向上起作用。
  * 没有闭式解，每个 tick 迭代求解（daqp 对 9 个变量很快）。移植到 C++ 时可以直接用 daqp 的 C 库。
"""
import numpy as np
import qpsolvers

from controllers.base import IKController


class Controller(IKController):
    name = "qp"
    DEFAULTS = {**IKController.DEFAULTS,
                "w_post": 1e-3,                 # posture 权重
                "T_brake": 0.2,                 # s，限位"刹车"时间常数
                "a_max_arm": 20.0, "a_max_wrist": 60.0}   # 关节加速度上限 rad/s²

    def setup(self):
        p = self.p
        self.amax = np.r_[np.full(7, p["a_max_arm"]), np.full(2, p["a_max_wrist"])]
        self.n_fail = 0

    def solve(self, J, v, q):
        p = self.p
        Wx, Wq = self.weights()
        n = len(q)
        P = J.T @ (Wx[:, None] * J) + p["lam"] ** 2 * np.diag(Wq) + p["w_post"] * np.eye(n)
        c = -(J.T @ (Wx * v) + p["w_post"] * p["k_post"] * (self.q_rest - q))

        lb_pv = np.maximum((self.q_lo + p["margin"] - q) / p["T_brake"], -self.vmax)
        ub_pv = np.minimum((self.q_hi - p["margin"] - q) / p["T_brake"], self.vmax)
        lb = np.maximum(lb_pv, self.dq_prev - self.amax * self.dt)
        ub = np.minimum(ub_pv, self.dq_prev + self.amax * self.dt)
        bad = lb > ub                              # 加速度约束和位置/速度约束冲突 → 加速度让位
        lb[bad], ub[bad] = lb_pv[bad], ub_pv[bad]

        dq = qpsolvers.solve_qp(P, c, lb=lb, ub=ub, solver="daqp")
        if dq is None:                             # 理论上不会发生（只有盒约束，总是可行）；兜底用无约束解
            self.n_fail += 1
            dq = np.clip(np.linalg.solve(P, -c), lb, ub)
        return dq
