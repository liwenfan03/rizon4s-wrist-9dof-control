"""
controller <-> backend 之间交换的数据类型，以及几个姿态小工具。

controller 只认识这里的结构，不知道底层是 MuJoCo 还是真机（Flexiv RDK + 高擎 CAN-FD）。
9 个关节当成一台机器人：同一个 1 kHz RT tick 里读 9 个关节的状态、发 9 个关节的命令（arm 和 wrist 之间没有额外的滞后）。
"""
from dataclasses import dataclass

import mujoco
import numpy as np

NJ = 9
ARM = slice(0, 7)       # Flexiv Rizon 4s J1–J7：网线 + RDK，RT joint impedance
WRIST = slice(7, 9)     # J8 pitch = 高擎 5036（CAN ID 2，皮带）；J9 roll = 高擎 4530（CAN ID 1）：MIT 模式
CONTROL_DT = 0.001      # RT 控制周期 1 kHz
JOINT_NAMES = ("joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7",
               "wrist_pitch_joint", "wrist_roll_joint")


@dataclass
class JointState:
    t: float                # s
    q: np.ndarray           # (9,) rad
    dq: np.ndarray          # (9,) rad/s
    tau: np.ndarray         # (9,) N·m，测到的关节力矩


@dataclass
class JointCommand:
    q_des: np.ndarray       # (9,) rad
    dq_des: np.ndarray      # (9,) rad/s，速度前馈
    tau_ff: np.ndarray      # (9,) N·m：每个关节需要的前馈力矩（9-DoF 全模型算的重力 g(q)）。
                            #   backend 决定怎么实现：Flexiv 内部已经补了一部分重力 → 只补差值；wrist → 直接作 MIT 的 τ_ff
    mode: str = "impedance" # "impedance"：驱动器做 PD 跟踪 q_des（Flexiv RT joint impedance + 高擎 MIT）
                            # "torque"：tau_ff 就是全部力矩，驱动器不做 PD（Flexiv RT joint torque，重力补偿关；
                            #           高擎 MIT kp = kd = 0）。动力学 controller（OSC）用这个


@dataclass
class TaskTarget:
    pos: np.ndarray         # (3,) m，TCP 目标位置（world 系）
    rot: np.ndarray         # (3,3)，TCP 目标姿态（world 系）
    vel: np.ndarray         # (3,) m/s，前馈线速度
    omega: np.ndarray       # (3,) rad/s，前馈角速度（world 系）

    @staticmethod
    def static(pos, rot):
        return TaskTarget(np.asarray(pos, float), np.asarray(rot, float).reshape(3, 3), np.zeros(3), np.zeros(3))


# ---------------------------------------------------------------- 姿态小工具
def mat2quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(R, dtype=float).ravel())
    return q


def rot_error(R_target, R):
    """world 系下把 R 转到 R_target 的旋转向量（rad）= log(R_target · Rᵀ)，取最短路径。"""
    qt, qc, qe, w = mat2quat(R_target), mat2quat(R), np.empty(4), np.empty(3)
    mujoco.mju_negQuat(qc, qc)
    mujoco.mju_mulQuat(qe, qt, qc)
    if qe[0] < 0:
        qe = -qe
    mujoco.mju_quat2Vel(w, qe, 1.0)
    return w


def rotvec2mat(w):
    """旋转向量 → 旋转矩阵（Rodrigues 公式）。"""
    th = np.linalg.norm(w)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if th < 1e-12:
        return np.eye(3) + K
    K /= th
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K
