"""
A1：加权阻尼最小二乘（weighted Damped Least Squares）+ 零空间 posture。全部是闭式解，没有迭代。

    主任务   min ‖J·dq − v‖²_Wx + λ²‖dq‖²_Wq
             → dq_task = J#·v,    J# = Wq⁻¹Jᵀ (J Wq⁻¹ Jᵀ + λ² Wx⁻¹)⁻¹     （6×6 的逆，数值上比 9×9 稳）
    零空间   dq = dq_task + N·dq_0,   N = I − J#·J
             dq_0 = k_post (q_rest − q) + k_lim · 限位排斥             （N 保证 dq_0 不改变 TCP，严格低优先级）

权重的含义：
    W_x (w_pos, w_ori)  任务做不到的时候（奇异、限位）位置和姿态谁先让步。任务能完全做到时几乎不起作用
    W_q (w_wrist)       冗余怎么分配：w_wrist 小 → 姿态主要靠 wrist；大 → 主要靠手臂
    λ                   阻尼：离奇异越近自动加大（σ_min < sigma_eps 时最多加到 lam_max）
    k_post / k_lim      零空间里的偏好：回到 home 姿态 / 远离关节限位

限位是"软"的：靠零空间排斥推开，真到了限位由 base 里的裁剪挡住（此时任务会有误差）——这是和 QP 的主要区别。
"""
import numpy as np

from controllers.base import IKController


class Controller(IKController):
    name = "dls"
    DEFAULTS = {**IKController.DEFAULTS,
                "lam_max": 0.1, "sigma_eps": 0.05,   # 自适应阻尼
                "k_lim": 2.0, "lim_zone": 0.15}      # 限位排斥：进入行程两端 15% 的区域后开始推（rad/s）

    def solve(self, J, v, q):
        p = self.p
        Wx, Wq = self.weights()
        Wq_inv = 1.0 / Wq

        # 自适应阻尼：J 的最小奇异值越小（越接近奇异），阻尼越大
        smin = np.linalg.svd(J * np.sqrt(Wq_inv), compute_uv=False)[-1]
        lam2 = p["lam"] ** 2
        if smin < p["sigma_eps"]:
            lam2 += (1 - (smin / p["sigma_eps"]) ** 2) * p["lam_max"] ** 2

        JWi = J * Wq_inv                                     # J · Wq⁻¹（按列缩放）
        A = JWi @ J.T + lam2 * np.diag(1.0 / Wx)             # 6×6
        J_pinv = np.linalg.solve(A, JWi).T                   # = Wq⁻¹Jᵀ A⁻¹  (9×6)
        dq_task = J_pinv @ v

        # 零空间：posture + 限位排斥
        rng = self.q_hi - self.q_lo
        zone = p["lim_zone"] * rng
        up = np.clip((q - (self.q_hi - zone)) / zone, 0, None)
        lo = np.clip(((self.q_lo + zone) - q) / zone, 0, None)
        dq_0 = p["k_post"] * (self.q_rest - q) + p["k_lim"] * (lo ** 2 - up ** 2)
        N = np.eye(len(q)) - J_pinv @ J
        return dq_task + N @ dq_0
