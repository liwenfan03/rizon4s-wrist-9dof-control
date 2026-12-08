#!/usr/bin/env python3
"""Step 2: 加载并检查 9DOF 机械臂模型（Flexiv 7DOF + 2DOF wrist）。

用法 (先 source ~/arm-env/bin/activate):
    python check_model.py                          # 默认 models/scene.xml
    python check_model.py models/xxx.urdf          # URDF 也能直接读
    python check_model.py models/scene.xml --flange flange --wrist wrist_base
    python check_model.py models/scene.xml --samples 2000   # 自碰撞随机采样次数
    python check_model.py models/scene.xml --key home       # 在 keyframe "home" 姿态检查

检查内容:
  1. 尺寸: nq / nv / nu 是否都等于 --expect-dof (默认 9)
  2. 运动链树: body -> joint 的父子结构和顺序
  3. 关节: 类型、范围、轴、damping / armature / frictionloss
  4. 执行器: 类型 (motor / position / velocity)、kp/kv、ctrlrange、forcerange
  5. 质量 / 惯量: 质量是否合理、惯量是否满足三角不等式
  6. flange -> wrist 坐标变换，以及 wrist 关节轴在 flange 坐标系下的方向
  7. 碰撞: q0 姿态的接触 + 随机姿态下的自碰撞频率（给出 <exclude> 建议）
  8. 重力力矩: q0 和随机姿态下的最大 |g(q)|，与执行器力矩上限比较

这个脚本只打印，不弹窗。看模型请用:
    python -m mujoco.viewer --mjcf=models/scene.xml
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

OBJ = mujoco.mjtObj
JNT_NAMES = {
    int(mujoco.mjtJoint.mjJNT_FREE): "free",
    int(mujoco.mjtJoint.mjJNT_BALL): "ball",
    int(mujoco.mjtJoint.mjJNT_SLIDE): "slide",
    int(mujoco.mjtJoint.mjJNT_HINGE): "hinge",
}

Q0: np.ndarray | None = None  # 检查用的初始姿态（qpos0 或 --key 指定的 keyframe）
errors: list[str] = []
warnings: list[str] = []


def err(msg: str) -> None:
    errors.append(msg)
    print(f"  [ERROR] {msg}")


def warn(msg: str) -> None:
    warnings.append(msg)
    print(f"  [WARN]  {msg}")


def header(title: str) -> None:
    print(f"\n{'=' * 78}\n{title}\n{'=' * 78}")


def name(m: mujoco.MjModel, obj, i: int) -> str:
    n = mujoco.mj_id2name(m, obj, i)
    return n if n else f"<{i}>"


def quat2mat(q: np.ndarray) -> np.ndarray:
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def mat2rpy(R: np.ndarray) -> np.ndarray:
    """URDF 约定: R = Rz(yaw) Ry(pitch) Rx(roll)，返回 [roll, pitch, yaw] (rad)。"""
    pitch = np.arcsin(np.clip(-R[2, 0], -1.0, 1.0))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


def fmt(v, p=3) -> str:
    return "[" + ", ".join(f"{x:+.{p}f}" for x in np.atleast_1d(v)) + "]"


# --------------------------------------------------------------------------- #
def load(path: Path) -> mujoco.MjModel:
    header(f"0. 加载模型: {path}")
    try:
        m = mujoco.MjModel.from_xml_path(str(path))
    except Exception as e:  # noqa: BLE001
        print(f"  加载失败:\n    {e}")
        msg = str(e)
        if "resource not found" in msg or "could not open file" in msg.lower() or "mesh" in msg.lower():
            print("  提示: 多半是 mesh 路径问题。先跑\n"
                  f"    python tools/check_mesh_paths.py {path.parent}\n"
                  "  URDF 被 MuJoCo 读取时会去掉目录只保留文件名，mesh 需要和 urdf 同目录，\n"
                  "  或者在 URDF 里加 <mujoco><compiler meshdir=\"meshes\" strippath=\"false\"/></mujoco>。")
        sys.exit(1)
    print(f"  MuJoCo {mujoco.__version__}   timestep = {m.opt.timestep * 1e3:.3f} ms "
          f"({1 / m.opt.timestep:.0f} Hz)   integrator = {mujoco.mjtIntegrator(m.opt.integrator).name}")
    print(f"  gravity = {fmt(m.opt.gravity, 2)}")
    return m


def check_sizes(m: mujoco.MjModel, expect: int) -> None:
    header("1. 尺寸")
    print(f"  nq = {m.nq}   nv = {m.nv}   nu = {m.nu}   (期望都是 {expect})")
    print(f"  nbody = {m.nbody}   njnt = {m.njnt}   ngeom = {m.ngeom}   nmesh = {m.nmesh}   "
          f"nsite = {m.nsite}   nmocap = {m.nmocap}   nkey = {m.nkey}")
    if m.nq != expect or m.nv != expect:
        types = Counter(JNT_NAMES[int(t)] for t in m.jnt_type)
        err(f"nq/nv = {m.nq}/{m.nv} != {expect}. 关节类型统计: {dict(types)}")
        if types.get("free"):
            print("          有 free joint: URDF 底座没有固定到 world？或场景里有可动物体。")
    if m.nu == 0:
        warn("nu = 0，模型里还没有 actuator（Step 4 再加，Step 3 重力测试可以先用 qfrc_applied）")
    elif m.nu != expect:
        warn(f"nu = {m.nu} != {expect}，有关节没有执行器或有多余执行器")


def print_tree(m: mujoco.MjModel) -> None:
    header("2. 运动链树 (body [质量] <- joint)")
    children: dict[int, list[int]] = {}
    for b in range(1, m.nbody):
        children.setdefault(int(m.body_parentid[b]), []).append(b)

    def rec(b: int, depth: int) -> None:
        jnts = [f"{name(m, OBJ.mjOBJ_JOINT, j)}({JNT_NAMES[int(m.jnt_type[j])]})"
                for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])] if m.body_jntnum[b] else []
        jtxt = ("  <- " + ", ".join(jnts)) if jnts else ("  (fixed)" if b else "")
        mocap = "  [mocap]" if m.body_mocapid[b] >= 0 else ""
        print(f"  {'  ' * depth}{name(m, OBJ.mjOBJ_BODY, b)} [{m.body_mass[b]:.3f} kg]{jtxt}{mocap}")
        for c in children.get(b, []):
            rec(c, depth + 1)

    rec(0, 0)
    roots = children.get(0, [])
    if len([r for r in roots if m.body_mocapid[r] < 0 and m.body_jntnum[r] == 0 and children.get(r)]) > 1:
        warn("world 下有多棵运动链，确认哪一棵是机械臂")


def check_joints(m: mujoco.MjModel) -> None:
    header("3. 关节 (按 qpos 顺序；这就是 controller 里 q 的顺序)")
    print(f"  {'#':>2} {'name':<20} {'type':<6} {'qadr':>4} {'range [deg]':>22} {'axis(body)':>24} "
          f"{'damp':>7} {'arma':>7} {'fric':>7}")
    for j in range(m.njnt):
        t = int(m.jnt_type[j])
        d = m.jnt_dofadr[j]
        lo, hi = m.jnt_range[j]
        limited = bool(m.jnt_limited[j])
        if t == int(mujoco.mjtJoint.mjJNT_HINGE):
            rng = f"[{np.degrees(lo):+7.1f}, {np.degrees(hi):+7.1f}]" if limited else "unlimited"
        else:
            rng = f"[{lo:+.3f}, {hi:+.3f}]" if limited else "unlimited"
        print(f"  {j:>2} {name(m, OBJ.mjOBJ_JOINT, j):<20} {JNT_NAMES[t]:<6} {m.jnt_qposadr[j]:>4} {rng:>22} "
              f"{fmt(m.jnt_axis[j], 2):>24} {m.dof_damping[d]:>7.3f} {m.dof_armature[d]:>7.4f} "
              f"{m.dof_frictionloss[d]:>7.3f}")

    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    unlimited = [name(m, OBJ.mjOBJ_JOINT, j) for j in hinges if not m.jnt_limited[j]]
    if unlimited:
        warn(f"没有限位的关节: {unlimited}")
    nodamp = [name(m, OBJ.mjOBJ_JOINT, j) for j in hinges if m.dof_damping[m.jnt_dofadr[j]] == 0]
    noarm = [name(m, OBJ.mjOBJ_JOINT, j) for j in hinges if m.dof_armature[m.jnt_dofadr[j]] == 0]
    if nodamp:
        warn(f"damping = 0: {nodamp}（Step 4 补上，否则仿真比真机'更灵敏'）")
    if noarm:
        warn(f"armature = 0: {noarm}（电机转子惯量 * 减速比^2，对小惯量的 wrist 关节尤其重要）")
    for j in hinges:
        lo, hi = m.jnt_range[j]
        if m.jnt_limited[j] and not (lo <= m.qpos0[m.jnt_qposadr[j]] <= hi):
            err(f"{name(m, OBJ.mjOBJ_JOINT, j)}: qpos0 = {m.qpos0[m.jnt_qposadr[j]]:.3f} 不在限位内")


def classify_actuator(m: mujoco.MjModel, a: int) -> tuple[str, str]:
    g, b = m.actuator_gainprm[a], m.actuator_biasprm[a]
    bt = int(m.actuator_biastype[a])
    if int(m.actuator_dyntype[a]) != int(mujoco.mjtDyn.mjDYN_NONE):
        return "dyn", f"dyntype={mujoco.mjtDyn(m.actuator_dyntype[a]).name}"
    if bt == int(mujoco.mjtBias.mjBIAS_NONE):
        return "motor", f"gain={g[0]:g}"
    if bt == int(mujoco.mjtBias.mjBIAS_AFFINE):
        if b[1] != 0:
            return "position", f"kp={g[0]:g} kv={-b[2]:g}"
        if b[2] != 0:
            return "velocity", f"kv={g[0]:g}"
    return "other", f"gain={g[:3]} bias={b[:3]}"


def check_actuators(m: mujoco.MjModel) -> None:
    header("4. 执行器 (按 ctrl 顺序)")
    if m.nu == 0:
        print("  (无)")
        return
    print(f"  {'#':>2} {'name':<20} {'joint':<18} {'kind':<9} {'params':<22} {'gear':>6} "
          f"{'ctrlrange':>18} {'forcerange':>18}")
    driven = []
    for a in range(m.nu):
        trn = int(m.actuator_trntype[a])
        tgt = int(m.actuator_trnid[a, 0])
        jname = name(m, OBJ.mjOBJ_JOINT, tgt) if trn == int(mujoco.mjtTrn.mjTRN_JOINT) else f"trn{trn}:{tgt}"
        if trn == int(mujoco.mjtTrn.mjTRN_JOINT):
            driven.append(tgt)
        kind, params = classify_actuator(m, a)
        cr = fmt(m.actuator_ctrlrange[a], 1) if m.actuator_ctrllimited[a] else "unlimited"
        fr = fmt(m.actuator_forcerange[a], 1) if m.actuator_forcelimited[a] else "unlimited"
        print(f"  {a:>2} {name(m, OBJ.mjOBJ_ACTUATOR, a):<20} {jname:<18} {kind:<9} {params:<22} "
              f"{m.actuator_gear[a, 0]:>6g} {cr:>18} {fr:>18}")
        if not m.actuator_ctrllimited[a] and not m.actuator_forcelimited[a]:
            warn(f"actuator {name(m, OBJ.mjOBJ_ACTUATOR, a)} 没有 ctrlrange/forcerange，力矩不会饱和，和真机不符")

    # 执行器顺序是否和关节顺序一致
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    if driven and driven != hinges[: len(driven)]:
        warn(f"执行器驱动的关节顺序 {driven} 和 qpos 关节顺序 {hinges} 不一致；"
             "controller 里 ctrl[i] 不一定对应 q[i]，要做映射")
    missing = [name(m, OBJ.mjOBJ_JOINT, j) for j in hinges if j not in driven]
    if missing:
        warn(f"没有执行器的关节: {missing}")


def check_inertia(m: mujoco.MjModel) -> None:
    header("5. 质量 / 惯量 (body 坐标系下的主惯量; ipos = 质心位置)")
    print(f"  {'name':<22} {'mass[kg]':>9} {'Ixx,Iyy,Izz (principal) [kg m^2]':>36} {'com (body)':>26}")
    total = 0.0
    for b in range(1, m.nbody):
        if m.body_mocapid[b] >= 0:
            continue
        mass = m.body_mass[b]
        I = m.body_inertia[b]
        total += mass
        print(f"  {name(m, OBJ.mjOBJ_BODY, b):<22} {mass:>9.4f} {fmt(I, 5):>36} {fmt(m.body_ipos[b], 3):>26}")
        bname = name(m, OBJ.mjOBJ_BODY, b)
        if mass < 1e-3 and m.body_jntnum[b] == 0:
            print(f"  {'':<22} ^ 固连的空 body（只是个坐标系标记），质量并到父 body，不影响动力学")
            continue
        if 0 < mass < 1e-3:
            warn(f"{bname}: 质量 {mass:g} kg 很小，可能是 URDF 里的占位值")
        if mass > 0:
            a, bb, c = sorted(I)
            if a + bb < c * (1 - 1e-6):
                err(f"{bname}: 惯量不满足三角不等式 {fmt(I, 5)}，物理上不可能")
            if I.min() <= 0:
                err(f"{bname}: 惯量有非正值 {fmt(I, 5)}")
            # 密度 sanity: 惯量 ~ m r^2，r 应该在 1 cm ~ 1 m
            r = np.sqrt(I.max() / mass)
            if r < 0.005 or r > 1.0:
                warn(f"{bname}: 回转半径 {r * 100:.1f} cm 不太合理（单位写错？g vs kg, mm vs m）")
    print(f"\n  机械臂总质量 = {total:.3f} kg")


def resolve_body(m: mujoco.MjModel, arg: str | None, keyword: str) -> int:
    if arg:
        b = mujoco.mj_name2id(m, OBJ.mjOBJ_BODY, arg)
        if b < 0:
            print(f"  找不到 body '{arg}'")
        return b
    for b in range(m.nbody):
        if keyword in name(m, OBJ.mjOBJ_BODY, b).lower():
            return b
    return -1


def check_frames(m: mujoco.MjModel, d: mujoco.MjData, flange_arg: str | None, wrist_arg: str | None) -> None:
    header("6. flange -> wrist 坐标变换 (在 q0 姿态)")
    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    fb = resolve_body(m, flange_arg, "flange")
    if fb < 0 and len(hinges) >= 7:
        fb = int(m.jnt_bodyid[hinges[6]])
        print(f"  没找到名字含 'flange' 的 body，用第 7 个关节所在的 body: {name(m, OBJ.mjOBJ_BODY, fb)}")
    if fb < 0:
        print("  跳过（用 --flange 指定）")
        return
    wb = resolve_body(m, wrist_arg, "wrist")
    if wb < 0 and len(hinges) >= 8:
        wb = int(m.jnt_bodyid[hinges[7]])

    R_f = d.xmat[fb].reshape(3, 3)
    p_f = d.xpos[fb]
    print(f"  flange body = {name(m, OBJ.mjOBJ_BODY, fb)}")
    print(f"    world pos = {fmt(p_f)}   world rpy[deg] = {fmt(np.degrees(mat2rpy(R_f)), 1)}")

    targets = []
    if wb >= 0:
        targets.append(("body", wb))
    for j in hinges[7:]:
        targets.append(("joint", j))
    for s in range(m.nsite):
        targets.append(("site", s))

    for kind, i in targets:
        if kind == "body":
            p_rel = R_f.T @ (d.xpos[i] - p_f)
            R_rel = R_f.T @ d.xmat[i].reshape(3, 3)
            print(f"  -> body  {name(m, OBJ.mjOBJ_BODY, i):<20} pos(in flange) = {fmt(p_rel)}  "
                  f"rpy[deg] = {fmt(np.degrees(mat2rpy(R_rel)), 1)}")
        elif kind == "joint":
            ax = R_f.T @ d.xaxis[i]
            anchor = R_f.T @ (d.xanchor[i] - p_f)
            print(f"  -> joint {name(m, OBJ.mjOBJ_JOINT, i):<20} axis(in flange) = {fmt(ax, 3)}  "
                  f"anchor(in flange) = {fmt(anchor)}")
        else:
            p_rel = R_f.T @ (d.site_xpos[i] - p_f)
            R_rel = R_f.T @ d.site_xmat[i].reshape(3, 3)
            print(f"  -> site  {name(m, OBJ.mjOBJ_SITE, i):<20} pos(in flange) = {fmt(p_rel)}  "
                  f"rpy[deg] = {fmt(np.degrees(mat2rpy(R_rel)), 1)}")
    print("  对照 CAD / 实物检查: wrist 底座到 flange 的偏移、两个 wrist 轴的方向和正方向。")


def robot_contacts(m: mujoco.MjModel, d: mujoco.MjData) -> list[tuple[str, str, float]]:
    out = []
    for i in range(d.ncon):
        c = d.contact[i]
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if b1 == 0 or b2 == 0:  # 和地面 / world 的接触不算自碰撞
            continue
        n1, n2 = sorted((name(m, OBJ.mjOBJ_BODY, b1), name(m, OBJ.mjOBJ_BODY, b2)))
        out.append((n1, n2, float(c.dist)))
    return out


def check_collisions(m: mujoco.MjModel, d: mujoco.MjData, n_samples: int, rng: np.random.Generator) -> None:
    header("7. 自碰撞")
    # 先看 contype/conaffinity：机器人自己的 geom 之间到底能不能碰
    robot_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] != 0
                   and (m.geom_contype[g] or m.geom_conaffinity[g])]
    can_self_collide = any(
        (m.geom_contype[g1] & m.geom_conaffinity[g2]) or (m.geom_contype[g2] & m.geom_conaffinity[g1])
        for i, g1 in enumerate(robot_geoms) for g2 in robot_geoms[i + 1:]
        if m.body_weldid[m.geom_bodyid[g1]] != m.body_weldid[m.geom_bodyid[g2]]
    )
    if not can_self_collide:
        warn("机器人 geom 的 contype/conaffinity 互不兼容 => 仿真里自碰撞被整个关掉了，"
             "手臂会穿过自己而不报错。下面的结果没有意义，自碰撞要靠 controller / 规划来避免")
    mujoco.mj_forward(m, d)
    home = robot_contacts(m, d)
    if home:
        pairs = sorted({(a, b) for a, b, _ in home})
        err(f"q0 姿态就有自碰撞: {', '.join(f'{a}<->{b}' for a, b in pairs)}")
        for a, b in pairs:
            depth = min(dist for x, y, dist in home if (x, y) == (a, b))
            print(f"          {a} <-> {b}   穿透 {-depth * 1000:.1f} mm")
        print("        如果是 flange / wrist 底座这类固连件，加:")
        for a, b in pairs:
            print(f'          <contact><exclude body1="{a}" body2="{b}"/></contact>')
    else:
        print("  q0: 无自碰撞")

    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and m.jnt_limited[j]]
    if not hinges or n_samples <= 0:
        return
    counts: Counter = Counter()
    q_ref = d.qpos.copy()
    for _ in range(n_samples):
        d.qpos[:] = q_ref
        for j in hinges:
            lo, hi = m.jnt_range[j]
            d.qpos[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
        mujoco.mj_kinematics(m, d)
        mujoco.mj_collision(m, d)
        for pair in {(a, b) for a, b, _ in robot_contacts(m, d)}:
            counts[pair] += 1
    print(f"\n  随机 {n_samples} 个关节限位内的姿态，自碰撞的 body 对（按频率排序）:")
    if not counts:
        print("    无")
    for (a, b), c in counts.most_common(15):
        pct = 100 * c / n_samples
        tag = "  <- 几乎总在碰，可能是几何重叠，考虑 <exclude>" if pct > 50 else ""
        print(f"    {pct:5.1f}%  {a} <-> {b}{tag}")
    print("  （手臂折叠时的碰撞是正常的；controller 里用零空间/限位避开即可）")
    d.qpos[:] = Q0
    mujoco.mj_forward(m, d)


def check_gravity(m: mujoco.MjModel, d: mujoco.MjData, n_samples: int, rng: np.random.Generator) -> None:
    header("8. 重力力矩 g(q) = qfrc_bias (qvel = 0)")
    d.qpos[:] = Q0
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    g0 = d.qfrc_bias.copy()

    hinges = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]
    gmax = np.abs(g0).copy()
    for _ in range(max(n_samples, 1)):
        for j in hinges:
            lo, hi = m.jnt_range[j] if m.jnt_limited[j] else (-np.pi, np.pi)
            d.qpos[m.jnt_qposadr[j]] = rng.uniform(lo, hi)
        mujoco.mj_forward(m, d)
        gmax = np.maximum(gmax, np.abs(d.qfrc_bias))

    # 每个 dof 的力矩上限（来自 joint 上的 motor 执行器）
    limit = np.full(m.nv, np.nan)
    for a in range(m.nu):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            continue
        dof = m.jnt_dofadr[m.actuator_trnid[a, 0]]
        gear = m.actuator_gear[a, 0]
        if m.actuator_forcelimited[a]:
            limit[dof] = np.max(np.abs(m.actuator_forcerange[a])) * abs(gear)
        elif m.actuator_ctrllimited[a] and classify_actuator(m, a)[0] == "motor":
            limit[dof] = np.max(np.abs(m.actuator_ctrlrange[a])) * abs(gear * m.actuator_gainprm[a, 0])

    print(f"  {'dof':>3} {'joint':<20} {'g(q0)':>10} {'max|g| random':>14} {'limit':>9} {'ratio':>7}")
    for v in range(m.nv):
        j = int(m.dof_jntid[v])
        lim = limit[v]
        ratio = gmax[v] / lim if np.isfinite(lim) and lim > 0 else np.nan
        flag = "  <- 重力就接近饱和!" if ratio > 0.8 else ""
        lim_s = f"{lim:9.2f}" if np.isfinite(lim) else "        -"
        r_s = f"{ratio:7.2f}" if np.isfinite(ratio) else "      -"
        print(f"  {v:>3} {name(m, OBJ.mjOBJ_JOINT, j):<20} {g0[v]:>10.3f} {gmax[v]:>14.3f} {lim_s} {r_s}{flag}")
        if ratio > 0.8:
            warn(f"{name(m, OBJ.mjOBJ_JOINT, j)}: 最坏姿态重力力矩 {gmax[v]:.2f} 占上限 {ratio * 100:.0f}%")
    print("  单位: N·m。真机对照: Flexiv 各关节额定力矩；wrist 电机的额定/峰值力矩。")
    d.qpos[:] = Q0
    mujoco.mj_forward(m, d)


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="models/scene.xml", type=Path)
    ap.add_argument("--expect-dof", type=int, default=9)
    ap.add_argument("--flange", help="flange body 名字（默认自动找含 'flange' 的 body）")
    ap.add_argument("--wrist", help="wrist 底座 body 名字（默认自动找含 'wrist' 的 body）")
    ap.add_argument("--samples", type=int, default=500, help="随机姿态采样数（碰撞 / 重力）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--key", help="用这个 keyframe 作为检查姿态 q0（默认用 qpos0）")
    args = ap.parse_args()

    if not args.model.exists():
        print(f"找不到 {args.model}。模型迁移过来后放到 models/ 下，或者把路径作为参数传进来。")
        return 1

    m = load(args.model)
    d = mujoco.MjData(m)
    global Q0
    keys = [name(m, OBJ.mjOBJ_KEY, k) for k in range(m.nkey)]
    if args.key:
        k = mujoco.mj_name2id(m, OBJ.mjOBJ_KEY, args.key)
        if k < 0:
            print(f"  没有 keyframe '{args.key}'，可选: {keys}")
            return 1
        Q0 = m.key_qpos[k].copy()
        print(f"  q0 = keyframe '{args.key}' = {fmt(Q0)}")
    else:
        Q0 = m.qpos0.copy()
        print(f"  q0 = qpos0（模型默认姿态，全 0）" + (f"；可用 --key 选 keyframe: {keys}" if keys else ""))
    d.qpos[:] = Q0
    mujoco.mj_forward(m, d)
    rng = np.random.default_rng(args.seed)

    check_sizes(m, args.expect_dof)
    print_tree(m)
    check_joints(m)
    check_actuators(m)
    check_inertia(m)
    check_frames(m, d, args.flange, args.wrist)
    check_collisions(m, d, args.samples, rng)
    check_gravity(m, d, args.samples, rng)

    header("汇总")
    print(f"  {len(errors)} 个 ERROR, {len(warnings)} 个 WARN")
    for e in errors:
        print(f"  [ERROR] {e}")
    for w in warnings:
        print(f"  [WARN]  {w}")
    print("\n  下一步: python -m mujoco.viewer --mjcf=" + str(args.model)
          + "  -> 右侧 Control/Joint 面板拖滑块，看轴方向和限位")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
