"""
仿真 backend：用 MuJoCo 模拟"真实"的 9-DoF 机器人和它的两种驱动器。

    backend = SimBackend(SimConfig(mount="0", tool="none"))
    state = backend.read_state()      # 和真机 backend 接口相同
    backend.send_command(cmd)         # 和真机 backend 接口相同
    backend.step()                    # 仿真专用：推进一个控制周期（1 ms）。真机上这一步就是"等下一个 RT tick"

模拟的内容（controller 都看不到）：
  J1–7  Flexiv RT joint impedance（在 Flexiv 控制柜里跑）
          τ = K (q_d' − q) + D (dq_d − dq) + g_flexiv(q),   D = 2ζ·sqrt(K·M_ii)
          g_flexiv 用 Flexiv 自己的模型：手臂 + 固定的 tool payload（wrist 冻结在 payload_q_wrist）。wrist 一动它就不准。
          gravity_offset=True 时，backend 把差值 Δg = g_9dof − g_flexiv 折算到目标位置：q_d' = q_d + Δg / K
  J8–9  高擎 S2 MIT（在电机里跑）
          τ = kp (q_d − q) + kd (dq_d − dq) + τ_ff + 摩擦前馈·tanh(dq_d / 0.005 圈/s)，限幅 ±τ_max（和 s2_tool 一样）
  cmd.mode == "torque"（动力学 controller）：驱动器不做 PD
          J1–7  Flexiv RT joint torque、重力补偿关：τ = τ_ff（Flexiv 的力矩环用关节力矩传感器补掉大部分摩擦，
                plant 里留下的 frictionloss 就是残差，和 impedance 模式一样）
          J8–9  MIT kp = kd = 0：τ = τ_ff + 摩擦前馈·sign(dq_d)（S2 没有力矩传感器，摩擦只能靠前馈）
          力矩在一个控制周期内保持不变（零阶保持），反馈要经过 1 tick 的命令延迟——这是和 impedance 模式的关键区别
  plant 参数：转子惯量 armature、库仑摩擦、粘滞阻尼。arm 是估计值；wrist 是 2026-12-09 真机实测
          （kp-sweep 拟合惯量、恒速摩擦），并用当天的回放数据验证过：同一条参考轨迹、同样的增益，
          sim 的 servo 误差 / 真机：几何平均 J8 1.09、J9 0.88（18 组 = 3 套增益 × 6 条轨迹，单组 0.5–1.6）
          wrist 的摩擦约束用硬参数（wrist_stiction）：参考静止时关节真的卡在死区里（|误差| < 摩擦 / kp），
          MuJoCo 默认的软约束会慢慢 creep 回目标，hold 误差只有真机的 1/3
  扰动（鲁棒性测试）：质量、转子惯量、摩擦的倍数，命令延迟，测量噪声 / 编码器分辨率，法兰位置偏差
"""
from collections import deque
from dataclasses import dataclass, fields, replace

import mujoco
import numpy as np

from common import ARM, CONTROL_DT, JOINT_NAMES, NJ, WRIST, JointCommand, JointState
from robot_model import ARMATURE_EST, TCP_SITE, load_spec

TURN = 2 * np.pi                       # 高擎 MIT 的 kp 单位是 Nm/圈，kd 是 Nm·s/圈
WRIST_BODIES = ("wrist_base", "wrist_pitch_link", "probe_roll_output", "linear_probe")   # 不存在的 body 会被跳过
ARM_BODIES = tuple(f"link{i}" for i in range(1, 8))


@dataclass
class SimConfig:
    mount: str = "0"
    tool: str = "none"                  # 末端工具；现在只有空 EE（工具安装面 = site tool_flange）
    tcp: str = ""                       # TCP site；空 = 这个 tool 的默认（none → tool_flange）
    physics_dt: float = 0.0005          # 物理步长；驱动器内环在每个物理步都算一次（比 1 kHz 命令快）
    delay_steps: int = 1                # 命令延迟（控制周期数）：RT 下 tick k 算出的命令在 tick k+1 生效

    # ---- Flexiv joint impedance（真机上用 robot.info().K_q_nom 和 SetJointImpedance 的值替换）
    arm_K: tuple = (3000., 3000., 2000., 2000., 1000., 1000., 1000.)    # N·m/rad（估计值）
    arm_zeta: float = 0.7
    payload_q_wrist: tuple = (0., 0.)   # 在 Flexiv 里设置 tool payload 时 wrist 的姿态
    gravity_offset: bool = True         # 用 q_d += Δg/K 补 Flexiv 固定 payload 的重力误差（第 3 题）

    # ---- 高擎 S2 MIT（J8 = 5036, J9 = 4530）。默认 = 2026-12-09 真机上调好的值（wrist 朝上放桌上、空 EE）
    wrist_kp: tuple = (350 / TURN, 300 / TURN)      # Nm/圈 → N·m/rad：55.7 / 47.7
    wrist_kd: tuple = (6.2 / TURN, 6.7 / TURN)      # Nm·s/圈 → N·m·s/rad：0.987 / 1.066（ζ ≈ 0.7 / 1.0）
    wrist_friction_ff: tuple = (0.25, 0.08)         # 摩擦前馈 N·m

    # ---- plant 参数（"真实"物理，controller 不知道）
    armature: tuple = ARMATURE_EST                                       # kg·m²，转子惯量×减速比²（估计值，见 robot_model）
    frictionloss: tuple = (0.1,) * 7 + (0.241, 0.078)                    # N·m；arm 是 Flexiv 力矩环补偿后的残差（估计）；wrist 是恒速实测的库仑摩擦
    damping: tuple = (0.1,) * 7 + (0.031, 0.0064)                        # N·m·s/rad；wrist 是恒速实测的粘滞系数
    wrist_stiction: bool = True                                          # wrist 摩擦用硬约束（真的卡住）；False = MuJoCo 默认软约束

    # ---- 扰动（1.0 / 0 = 无扰动）
    wrist_mass_scale: float = 1.0       # wrist + 工具的质量、惯量 ×
    arm_mass_scale: float = 1.0         # link1–7 的质量、惯量 ×（Flexiv 内部模型不知道）
    armature_scale: float = 1.0
    friction_scale: float = 1.0
    q_noise: float = 0.0                # 关节角测量噪声 std（rad）
    dq_noise: float = 0.0               # 关节速度测量噪声 std（rad/s）
    wrist_encoder_bits: int = 14        # >0 时把 wrist 的测量角量化到这个分辨率（S2 输出端 14 bit = 0.022°）
    flange_offset: float = 0.0          # 法兰沿 J7 轴的位置偏差（m）；模型 README 说可能差 39 mm
    seed: int = 0

    def override(self, **kw):
        """SimConfig().override(wrist_kp="40,40", tool="none") —— 支持命令行传进来的字符串。"""
        types = {f.name: type(f.default) for f in fields(self)}
        conv = {}
        for k, v in kw.items():
            if k not in types:
                raise KeyError(f"SimConfig has no field {k!r}")
            if isinstance(v, str):
                t = types[k]
                v = (tuple(float(x) for x in v.split(",")) if t is tuple else
                     v.lower() in ("1", "true", "yes") if t is bool else t(v))
            conv[k] = v
        return replace(self, **conv)


class SimBackend:
    def __init__(self, cfg: SimConfig = SimConfig(), target_marker: bool = False):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        # ---------- plant：真实物理（可以加扰动）
        spec = load_spec(cfg.mount, cfg.tool)
        for i, name in enumerate(JOINT_NAMES):
            j = spec.joint(name)
            j.armature = cfg.armature[i] * cfg.armature_scale
            j.frictionloss = cfg.frictionloss[i] * cfg.friction_scale
            j.damping = [cfg.damping[i], 0, 0]           # MuJoCo 4.x: damping 是 3 维（线性项在第 0 个）
        if cfg.flange_offset:
            spec.body("flange").pos[2] += cfg.flange_offset
        if target_marker:
            self._add_target_marker(spec)
        self.model = spec.compile()
        self.model.opt.timestep = cfg.physics_dt
        if cfg.wrist_stiction:
            # 摩擦约束的 solref 时间常数取 MuJoCo 允许的下限附近，solimp 接近 1 → 静止时几乎不 creep
            self.model.dof_solref[WRIST] = (max(0.002, 2 * cfg.physics_dt), 1.0)
            self.model.dof_solimp[WRIST, :3] = (0.99, 0.999, 0.001)
        for names, s in ((WRIST_BODIES, cfg.wrist_mass_scale), (ARM_BODIES, cfg.arm_mass_scale)):
            for b in names:
                if s != 1.0 and mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, b) >= 0:
                    self.model.body(b).mass[:] *= s
                    self.model.body(b).inertia[:] *= s
        self.data = mujoco.MjData(self.model)
        mujoco.mj_setConst(self.model, self.data)

        # ---------- Flexiv 控制柜里的模型：名义质量 + 名义转子惯量，wrist 当成固定 payload
        fspec = load_spec(cfg.mount, cfg.tool)
        for i, name in enumerate(JOINT_NAMES):
            fspec.joint(name).armature = cfg.armature[i]
        self.fx_model = fspec.compile()
        self.fx_model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.fx_data = mujoco.MjData(self.fx_model)
        self._M = np.zeros((NJ, NJ))

        self.n_sub = int(round(CONTROL_DT / cfg.physics_dt))
        self.K = np.asarray(cfg.arm_K)
        self.kp, self.kd = np.asarray(cfg.wrist_kp), np.asarray(cfg.wrist_kd)
        self.tau_max = self.model.actuator_ctrlrange[:, 1].copy()
        self.site = self.model.site(cfg.tcp or TCP_SITE[cfg.tool]).id
        self.tcp_body = self.model.site_bodyid[self.site]
        self.reset()

    # ------------------------------------------------------------------ 接口（和真机 backend 一样）
    def read_state(self) -> JointState:
        d, c = self.data, self.cfg
        q, dq = d.qpos.copy(), d.qvel.copy()
        if c.q_noise:
            q += self.rng.normal(0, c.q_noise, NJ)
        if c.dq_noise:
            dq += self.rng.normal(0, c.dq_noise, NJ)
        if c.wrist_encoder_bits:
            res = 2 * np.pi / 2 ** c.wrist_encoder_bits
            q[WRIST] = np.round(q[WRIST] / res) * res
        self._q_meas = q
        return JointState(d.time, q, dq, d.ctrl.copy())

    def send_command(self, cmd: JointCommand):
        """把 controller 的命令换成两种驱动器各自能接受的形式，放进延迟队列。"""
        ff = np.asarray(self.cfg.wrist_friction_ff) * np.tanh(cmd.dq_des[WRIST] / (0.005 * TURN))   # 平滑的 sign()，同 s2_tool
        if cmd.mode == "torque":
            tau = cmd.tau_ff.copy()
            tau[WRIST] += ff
            self.queue.append(("torque", tau))
            return
        q_d = cmd.q_des.copy()
        if self.cfg.gravity_offset:
            # Flexiv RT joint impedance 只收 (q, dq, ddq)，不收力矩前馈 → 把重力差值折算进目标位置
            g_fx = self._flexiv_gravity(self._q_meas)
            q_d[ARM] += (cmd.tau_ff[ARM] - g_fx[ARM]) / self.K
        self.queue.append(("impedance", q_d, cmd.dq_des.copy(), cmd.tau_ff[WRIST] + ff))

    def step(self):
        """推进一个控制周期：n_sub 个物理步，两种驱动器的内环在每个物理步都重新计算。"""
        if len(self.queue) > self.cfg.delay_steps:
            self.active = self.queue.popleft()
        m, d = self.model, self.data
        d.qfrc_applied[:] = 0
        if np.any(self.force):
            mujoco.mj_applyFT(m, d, self.force, np.zeros(3), d.site_xpos[self.site], self.tcp_body, d.qfrc_applied)

        if self.active[0] == "torque":
            self.tau_cmd = self.active[1]
            d.ctrl[:] = np.clip(self.tau_cmd, -self.tau_max, self.tau_max)
            for _ in range(self.n_sub):
                mujoco.mj_step(m, d)
            return

        _, q_d, dq_d, tau_ff_w = self.active
        # Flexiv 内部：重力补偿 + 按惯量定阻尼（每个控制周期算一次；重力在 1 ms 里几乎不变）
        g_fx = self._flexiv_gravity(d.qpos, need_M=True)
        D = 2 * self.cfg.arm_zeta * np.sqrt(self.K * np.diag(self._M)[ARM])

        for _ in range(self.n_sub):
            q, dq = d.qpos, d.qvel
            tau = np.empty(NJ)
            tau[ARM] = self.K * (q_d[ARM] - q[ARM]) + D * (dq_d[ARM] - dq[ARM]) + g_fx[ARM]
            tau[WRIST] = self.kp * (q_d[WRIST] - q[WRIST]) + self.kd * (dq_d[WRIST] - dq[WRIST]) + tau_ff_w
            self.tau_cmd = tau                                  # 限幅前，用来统计饱和
            d.ctrl[:] = np.clip(tau, -self.tau_max, self.tau_max)
            mujoco.mj_step(m, d)

    # ------------------------------------------------------------------ 仿真专用
    def reset(self, q0=None):
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        if q0 is not None:
            d.qpos[:] = q0
        mujoco.mj_forward(m, d)
        self.force = np.zeros(3)
        self._q_meas = d.qpos.copy()
        # 第一条命令到达之前：原地保持（用名义模型的全 9-DoF 重力）
        self.fx_data.qpos[:] = d.qpos
        mujoco.mj_forward(self.fx_model, self.fx_data)
        g = self.fx_data.qfrc_bias.copy()
        self.queue = deque()
        self.active = ("impedance", d.qpos.copy(), np.zeros(NJ), g[WRIST])
        self.tau_cmd = np.zeros(NJ)

    def set_force(self, f):
        """在 TCP 上施加外力（world 系，N），模拟推一下。"""
        self.force = np.asarray(f, float)

    def tcp_pose(self):
        """真实的 TCP 位姿（plant 的 ground truth，用来算指标）。"""
        return self.data.site_xpos[self.site].copy(), self.data.site_xmat[self.site].reshape(3, 3).copy()

    def _flexiv_gravity(self, q, need_M=False):
        """Flexiv 控制柜算的重力：只知道 J1–7，wrist 在它眼里是冻结在 payload_q_wrist 的固定负载。"""
        fd = self.fx_data
        fd.qpos[ARM] = q[ARM]
        fd.qpos[WRIST] = self.cfg.payload_q_wrist
        fd.qvel[:] = 0
        mujoco.mj_forward(self.fx_model, fd)
        if need_M:
            mujoco.mj_fullM(self.fx_model, fd, self._M)
        return fd.qfrc_bias.copy()

    @staticmethod
    def _add_target_marker(spec):
        """可视化用的 mocap 目标（不参与碰撞）：一个小球 + RGB 三根轴。在 viewer 里双击它，Ctrl+右键拖动。"""
        b = spec.worldbody.add_body(name="target", mocap=True)
        kw = dict(contype=0, conaffinity=0, group=1)
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[0.012, 0, 0], rgba=[1, 1, 0, 0.5], **kw)
        for axis, rgba in zip(np.eye(3), ([1, 0, 0, 0.8], [0, 1, 0, 0.8], [0, 0, 1, 0.8])):
            b.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, fromto=np.r_[0, 0, 0, axis * 0.06], size=[0.003, 0, 0],
                       rgba=rgba, **kw)
