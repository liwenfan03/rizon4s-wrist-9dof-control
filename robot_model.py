"""
加载 9-DoF 模型（Rizon 4s + 两轴 wrist）。

模型 repo `models/rizon4s-wrist-9dof-mujoco/` 保持原样不改；装不装末端工具在这里加载时用 MjSpec 决定：

    from robot_model import load_model, TCP_SITE
    model = load_model(mount="0", tool="probe")    # 现在真机上的配置（默认）
    model = load_model(mount="90", tool="none")    # 去掉探头
    tcp = model.site(TCP_SITE["none"]).id

两种 tool 都有 site `tool_flange`（wrist roll 输出端的远端面）；tool="probe" 还有探头声学面的 `acoustic_tcp`。

注意：探头不是"小配件"。去掉它，wrist pitch 关节的惯量会降到原来的约 1/40（0.016 → 0.0004 kg·m²），
pitch 的重力矩从约 0.69 降到 0.02 N·m。所以仿真里的 tool 必须和真机上实际装的一致，否则 wrist 的增益会调错。
"""
from pathlib import Path

import mujoco

MODEL_DIR = Path(__file__).resolve().parent / "models" / "rizon4s-wrist-9dof-mujoco"
MOUNTS = ("0", "90")
TCP_SITE = {"probe": "acoustic_tcp", "none": "tool_flange"}   # tool -> 默认 TCP site

# probe_roll_output 坐标系下，roll 轴上、输出件（探头夹持件）远端面的中心，z 沿 roll 轴朝外。
# z = 0.197 m 来自 probe_roll_output 网格包围盒的 z_max。换成别的工具时，按实际的安装面改这里。
TOOL_FLANGE_POS = (0.0, 0.0, 0.197)


def load_spec(mount: str = "0", tool: str = "probe") -> mujoco.MjSpec:
    """返回还没编译的 MjSpec，方便在编译前继续改（加 mocap 目标、障碍物、传感器……）。"""
    if mount not in MOUNTS:
        raise ValueError(f"mount must be one of {MOUNTS}, got {mount!r}")
    if tool not in TCP_SITE:
        raise ValueError(f"tool must be one of {tuple(TCP_SITE)}, got {tool!r}")

    spec = mujoco.MjSpec.from_file(str(MODEL_DIR / f"scene_mount{mount}.xml"))
    spec.body("probe_roll_output").add_site(
        name="tool_flange", pos=TOOL_FLANGE_POS, size=[0.004, 0, 0], rgba=[0.2, 0.8, 0.2, 1], group=4)
    if tool == "none":
        spec.delete(spec.body("linear_probe"))      # 连同它的网格、碰撞体和 acoustic_tcp 一起删掉
    return spec


def load_model(mount: str = "0", tool: str = "probe") -> mujoco.MjModel:
    return load_spec(mount, tool).compile()
