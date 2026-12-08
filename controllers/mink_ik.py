"""
A2b：用 mink 库做 QP 版 differential IK（https://github.com/kevinzakka/mink）。

mink 的写法是"声明任务 + 代价 + 约束"，它自己拼 QP 并求解：
    FrameTask(TCP)     position_cost / orientation_cost   ← W_x
    DampingTask        每个关节的代价                      ← λ²·W_q
    PostureTask        回到 home 的代价                    ← w_post, k_post
    ConfigurationLimit 关节位置限位（硬约束）
    VelocityLimit      关节速度限位（硬约束）

为了和 DLS / QP 公平比较，期望的 TCP 速度 v 由 base 统一算（同样的增益、前馈、限幅）。
mink 的 FrameTask 是"一步消除误差"（gain = 1）的形式，所以这里给它一个"虚拟目标"：
    p_v = p + v_lin·dt,   R_v = exp(v_ang·dt)·R     → mink 解出来的 TCP 速度正好是 v。
"""
import mink
import numpy as np

from common import JOINT_NAMES, rotvec2mat
from controllers.base import IKController


class Controller(IKController):
    name = "mink"
    DEFAULTS = {**IKController.DEFAULTS, "w_post": 1e-3}

    def setup(self):
        p = self.p
        Wx, Wq = self.weights()
        self.config = mink.Configuration(self.model)
        # mink 的代价乘在残差上（平方后进入目标函数），所以这里取平方根，和 DLS / QP 的权重含义一致
        self.frame = mink.FrameTask(self.tcp_site, "site", position_cost=np.sqrt(Wx[:3]),
                                    orientation_cost=np.sqrt(Wx[3:]), gain=1.0)
        self.damping = mink.DampingTask(self.model, cost=p["lam"] * np.sqrt(Wq))
        self.posture = mink.PostureTask(self.model, cost=np.sqrt(p["w_post"]), gain=p["k_post"] * self.dt)
        self.posture.set_target(self.q_rest)
        self.limits = [mink.ConfigurationLimit(self.model, gain=0.95, min_distance_from_limits=p["margin"]),
                       mink.VelocityLimit(self.model, dict(zip(JOINT_NAMES, self.vmax)))]
        self.tasks = [self.frame, self.damping, self.posture]

    def solve(self, J, v, q):
        self.config.update(q)
        R_v = rotvec2mat(v[3:] * self.dt) @ self.R
        p_v = self.x + v[:3] * self.dt
        self.frame.set_target(mink.SE3.from_rotation_and_translation(mink.SO3.from_matrix(R_v), p_v))
        return mink.solve_ik(self.config, self.tasks, self.dt, solver="daqp", limits=self.limits)
