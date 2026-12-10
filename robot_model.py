"""
加载 9-DoF 模型（Rizon 4s + 两轴 wrist）。

模型 repo `models/rizon4s-wrist-9dof-mujoco/` 里末端工具默认不装（探头在 XML 里被注释掉了，要用就去掉注释）。
工具的安装点是 MJCF 里的 site `tool_flange`（wrist roll 输出件的远端面）。以后装 UMI 等工具，在 load_spec 里
用 MjSpec 往 `probe_roll_output` 上加 body（质量、惯量、TCP site），不用改模型 repo：

    from robot_model import load_model, TCP_SITE
    model = load_model(mount="0")                  # 空 EE（默认）
    model = load_model(mount="90", tool="none")
    tcp = model.site(TCP_SITE["none"]).id

工具的质量必须和真机一致：wrist 的重力前馈 τ_ff 和 Flexiv 的 payload 都是从模型算的；wrist 的 MIT 增益也该
跟着工具重算，见 wrist_gains()。
"""
from pathlib import Path

import mujoco
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models" / "rizon4s-wrist-9dof-mujoco"
MOUNTS = ("0", "90")
TCP_SITE = {"none": "tool_flange"}   # tool -> 默认 TCP site。以后加 "umi": "umi_tcp" 之类

# 转子惯量（电机转子惯量 × 减速比²，kg·m²），模型 XML 里没有。
# 仿真的 plant、Flexiv 的内部模型、动力学 controller（OSC）都用这一组名义值。
#   J1–7：估计值（真机上要辨识或查手册）
#   J8–9：2026-12-09 真机 kp-sweep 拟合的总惯量（J8 ≈ 0.009，J9 ≈ 0.0055 kg·m²，wrist 单独放在桌上、空 EE）
#         减去模型连杆的 M_ii（0.0004 / 0.0001）。装上 UMI 之后连杆部分会变，转子部分不变
ARMATURE_EST = (0.4, 0.4, 0.2, 0.2, 0.1, 0.1, 0.1, 0.0086, 0.0054)


def load_spec(mount: str = "0", tool: str = "none") -> mujoco.MjSpec:
    """返回还没编译的 MjSpec，方便在编译前继续改（加工具、mocap 目标、障碍物、传感器……）。"""
    if mount not in MOUNTS:
        raise ValueError(f"mount must be one of {MOUNTS}, got {mount!r}")
    if tool not in TCP_SITE:
        raise ValueError(f"tool must be one of {tuple(TCP_SITE)}, got {tool!r}")
    return mujoco.MjSpec.from_file(str(MODEL_DIR / f"scene_mount{mount}.xml"))


def load_model(mount: str = "0", tool: str = "none") -> mujoco.MjModel:
    return load_spec(mount, tool).compile()


def wrist_gains(model: mujoco.MjModel, omega: float = 40.0, zeta: float = 0.7, q=None,
                armature=ARMATURE_EST[7:]):
    """按模型算 wrist 两个关节的 MIT 增益：kp = I·ω²，kd = 2ζ·sqrt(kp·I)。

    I = 关节的等效惯量 = 质量矩阵对角元 M_ii（含转子惯量和它外面的所有连杆 + 工具）。换了末端工具，
    只要模型里的工具质量 / 惯量是对的，重新调用一次就得到新的增益。q 默认用 home 姿态。
    返回 (kp, kd, I)，单位 N·m/rad、N·m·s/rad、kg·m²（高擎 MIT 要的 Nm/圈 = 乘以 2π）。
    """
    d = mujoco.MjData(model)
    d.qpos[:] = model.key("home").qpos if q is None else q
    saved = model.dof_armature[7:9].copy()
    model.dof_armature[7:9] = armature
    mujoco.mj_forward(model, d)
    M = np.zeros((model.nv, model.nv))
    mujoco.mj_fullM(model, d, M)
    model.dof_armature[7:9] = saved
    I = np.diag(M)[7:9].copy()
    kp = I * omega ** 2
    kd = 2 * zeta * np.sqrt(kp * I)
    return kp, kd, I
