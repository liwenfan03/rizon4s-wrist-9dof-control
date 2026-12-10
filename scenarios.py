"""
评价用的标准测试场景（第 2 题）。每个场景 = 一条 1 kHz 采样的 TCP 目标轨迹 + 可选的外力 + 算指标用的信息。
都从 home 姿态的 TCP 出发，所以 0° / 90° mount、有无探头都跑同一套。

    S1_hold         静止保持 6 s，t = 2.0–2.2 s 在 TCP 上推 10 N        → 静差、漂移、抗扰
    S2_steps        平移 5 cm（x、z）和旋转 15°（绕 x、z）的阶跃，各 1.5 s → 上升 / 调节时间、超调
    S3_circle_*     水平圆 r = 8 cm，0.05 / 0.10 / 0.20 m/s             → 跟踪误差
    S3_fig8         竖直面 8 字 + 姿态 ±15° 摆动                        → 位置和姿态一起跟踪
    S4_orient       TCP 不动，绕 x / y 倾斜 ±30°，绕工具轴转 ±90°      → arm 和 wrist 怎么分工
    S5_limits       倾斜 75°、绕工具轴转 170°（逼近 wrist 限位）       → 限位余量
    S6_cyclic       同一个圆连续 6 圈                                   → 冗余会不会越跑越偏
    S8_wrist_sing   TCP 不动：绕世界 y 摆 ±25°，然后工具轴画 20° 的圆锥 2 圈 → wrist singular alignment
                    （home 时 J8 = 0、J7 ∥ J9，wrist 没法绕 y 转；圆锥让 J8 反复穿过 0，而这时绕 y 的转动最大）
    S9_reach        沿水平径向往外伸 0.375 m（离 workspace 边缘 ~1 cm，肘几乎伸直），停 1 s，收回 → 接近奇异
"""
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial.transform import Rotation

from common import CONTROL_DT, TaskTarget

DT = CONTROL_DT


@dataclass
class Scenario:
    name: str
    kind: str                       # hold | steps | track | limits | cyclic
    pos: np.ndarray                 # (N, 3)
    rot: np.ndarray                 # (N, 3, 3)
    force: np.ndarray               # (N, 3) 施加在 TCP 上的外力（world）
    info: dict = field(default_factory=dict)
    vel: np.ndarray = None
    omega: np.ndarray = None

    def __post_init__(self):
        # 前馈速度用中心差分从轨迹本身算出来
        self.vel = np.gradient(self.pos, DT, axis=0)
        r = Rotation.from_matrix(self.rot)
        w = np.zeros((len(self.pos), 3))
        w[1:-1] = (r[2:] * r[:-2].inv()).as_rotvec() / (2 * DT)
        self.omega = w

    @property
    def N(self):
        return len(self.pos)

    def target(self, k) -> TaskTarget:
        k = min(k, self.N - 1)
        return TaskTarget(self.pos[k], self.rot[k], self.vel[k], self.omega[k])


# ---------------------------------------------------------------- 轨迹小工具
def _t(T):
    return np.arange(int(round(T / DT))) * DT


def _quintic(x):
    x = np.clip(x, 0, 1)
    return x ** 3 * (10 - 15 * x + 6 * x ** 2)


def _phase(T, total, ramp=0.5, hold=0.5):
    """0 → total 的相位，速度两端平滑加减速，最后静止 hold 秒。返回 (t, φ)。"""
    t = _t(T + hold)
    u = np.minimum(1.0, np.minimum(_quintic(t / ramp), _quintic((T - t) / ramp)))
    u[t >= T] = 0
    phi = np.cumsum(u)
    return t, phi * total / phi[-1]


def _rot(axis, ang):
    return Rotation.from_rotvec(np.asarray(axis, float) * ang).as_matrix()


def _tile(R0, n):
    return np.repeat(R0[None], n, 0)


# ---------------------------------------------------------------- 场景
def hold(p0, R0):
    t = _t(6.0)
    f = np.zeros((len(t), 3))
    f[(t >= 2.0) & (t < 2.2)] = [0, 10.0, 0]
    return Scenario("S1_hold", "hold", np.repeat(p0[None], len(t), 0), _tile(R0, len(t)), f,
                    dict(static=(0.5, 2.0), push=(2.0, 2.2), drift=(5.0, 6.0)))


def steps(p0, R0, seg=1.5):
    ex, ez = np.eye(3)[0], np.eye(3)[2]
    plan = [("pos", ex * 0.05), None, ("pos", ez * 0.05), None,
            ("rot", ex * np.deg2rad(15)), None, ("rot", ez * np.deg2rad(15)), None]
    n = int(round(seg / DT))
    P, Rs, info = [], [], []
    prev = (p0, R0)
    for i, s in enumerate(plan):
        if s is None:
            cur = (p0, R0)
        elif s[0] == "pos":
            cur = (p0 + s[1], R0)
        else:
            cur = (p0, _rot(s[1] / np.linalg.norm(s[1]), np.linalg.norm(s[1])) @ R0)
        kind = "pos" if s and s[0] == "pos" or (s is None and plan[i - 1][0] == "pos") else "rot"
        info.append(dict(k0=i * n, k1=(i + 1) * n, kind=kind, frm=prev, to=cur))
        P.append(np.repeat(cur[0][None], n, 0))
        Rs.append(_tile(cur[1], n))
        prev = cur
    P, Rs = np.concatenate(P), np.concatenate(Rs)
    return Scenario("S2_steps", "steps", P, Rs, np.zeros_like(P), dict(steps=info))


def circle(p0, R0, speed, r=0.08, laps=1, name=None):
    T = laps * 2 * np.pi * r / speed + 0.5          # +0.5 s 补偿加减速
    t, phi = _phase(T, laps * 2 * np.pi)
    P = p0 + r * np.c_[np.sin(phi), np.cos(phi) - 1, np.zeros_like(phi)]
    lap_k = [int(np.argmax(phi >= 2 * np.pi * i - 1e-9)) for i in range(laps + 1)]
    kind = "cyclic" if laps > 1 else "track"
    return Scenario(name or f"S3_circle_{speed:.2f}", kind, P, _tile(R0, len(t)), np.zeros_like(P),
                    dict(laps=lap_k, speed=speed))


def fig8(p0, R0, T=8.0, a=0.10, b=0.06, ang=np.deg2rad(15)):
    t, phi = _phase(T, 2 * np.pi)
    P = p0 + np.c_[np.zeros_like(phi), a * np.sin(phi), b / 2 * np.sin(2 * phi)]
    Rs = np.array([_rot([1, 0, 0], ang * np.sin(f)) @ _rot([0, 1, 0], ang * np.sin(2 * f)) @ R0 for f in phi])
    return Scenario("S3_fig8", "track", P, Rs, np.zeros_like(P))


def orient(p0, R0, tilt=np.deg2rad(30), roll=np.deg2rad(90)):
    Rs = []
    for axis, A, local, T in (([1, 0, 0], tilt, False, 4.0), ([0, 1, 0], tilt, False, 4.0), ([0, 0, 1], roll, True, 6.0)):
        _, phi = _phase(T, 2 * np.pi, hold=0.2)
        for f in phi:
            dR = _rot(axis, A * np.sin(f))
            Rs.append(R0 @ dR if local else dR @ R0)
    Rs = np.array(Rs)
    return Scenario("S4_orient", "track", np.repeat(p0[None], len(Rs), 0), Rs, np.zeros((len(Rs), 3)))


def limits(p0, R0, tilt=np.deg2rad(75), roll=np.deg2rad(170)):
    Rs = []
    for axis, A, local in (([0, 1, 0], tilt, False), ([0, 0, 1], roll, True)):
        go = _quintic(_t(3.0) / 3.0)
        prof = np.r_[go, np.ones(1000), go[::-1], np.zeros(300)]
        for s in prof:
            dR = _rot(axis, A * s)
            Rs.append(R0 @ dR if local else dR @ R0)
    Rs = np.array(Rs)
    return Scenario("S5_limits", "limits", np.repeat(p0[None], len(Rs), 0), Rs, np.zeros((len(Rs), 3)))


def wrist_sing(p0, R0, tilt=np.deg2rad(25), cone=np.deg2rad(20), T_y=3.0, T_cone=7.0, ramp=1.0):
    Rs = []
    _, phi = _phase(T_y, 2 * np.pi, hold=0.3)                  # 绕世界 y 摆一个周期
    Rs += [_rot([0, 1, 0], tilt * np.sin(f)) @ R0 for f in phi]
    t = _t(T_cone + 0.3)                                         # 圆锥：倾斜轴在水平面里转 2 圈，幅值两端平滑
    A = cone * np.minimum(1.0, np.minimum(_quintic(t / ramp), _quintic((T_cone - t) / ramp)))
    A[t >= T_cone] = 0
    psi = 2 * 2 * np.pi * np.minimum(t, T_cone) / T_cone
    Rs += [_rot([np.cos(s), np.sin(s), 0], a) @ R0 for a, s in zip(A, psi)]
    Rs = np.array(Rs)
    return Scenario("S8_wrist_sing", "track", np.repeat(p0[None], len(Rs), 0), Rs, np.zeros((len(Rs), 3)))


# 肩（link2 原点）的水平位置：S9 沿 肩 → TCP 的水平方向往外伸（mount 0 / 90 的 home TCP 都在肩的前方）
SHOULDER_XY = np.array([0.0055, -0.0295])


def reach(p0, R0, dist=0.375, T=3.0, hold=1.0):
    u = np.r_[p0[:2] - SHOULDER_XY, 0.0]
    u /= np.linalg.norm(u)
    go = _quintic(_t(T) / T)
    prof = np.r_[go, np.ones(int(round(hold / DT))), go[::-1], np.zeros(300)]
    P = p0 + dist * prof[:, None] * u
    return Scenario("S9_reach", "track", P, _tile(R0, len(P)), np.zeros_like(P), dict(dist=dist))


ALL = ("S1_hold", "S2_steps", "S3_circle_0.05", "S3_circle_0.10", "S3_circle_0.20", "S3_fig8",
       "S4_orient", "S5_limits", "S6_cyclic", "S8_wrist_sing", "S9_reach")


def build(name, p0, R0) -> Scenario:
    if name == "S1_hold":
        return hold(p0, R0)
    if name == "S2_steps":
        return steps(p0, R0)
    if name.startswith("S3_circle_"):
        return circle(p0, R0, float(name.split("_")[-1]))
    if name == "S3_fig8":
        return fig8(p0, R0)
    if name == "S4_orient":
        return orient(p0, R0)
    if name == "S5_limits":
        return limits(p0, R0)
    if name == "S6_cyclic":
        return circle(p0, R0, 0.15, laps=6, name="S6_cyclic")
    if name == "S8_wrist_sing":
        return wrist_sing(p0, R0)
    if name == "S9_reach":
        return reach(p0, R0)
    raise KeyError(f"unknown scenario {name!r}; choose from {ALL}")
