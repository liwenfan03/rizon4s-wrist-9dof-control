"""
评价体系（第 2 题）：从一次 run 的 log 算指标，再汇总成一张成绩单。

误差拆成三部分，用来定位问题出在哪一层：
    IK 误差      ‖x_target − FK(q_ref)‖          controller 自己的参考轨迹有没有到位（限位、奇异、速度限幅）
    arm 伺服误差  J_arm  · (q_ref − q)            Flexiv 关节阻抗跟不跟得上
    wrist 伺服误差 J_wrist · (q_ref − q)          高擎 MIT 跟不跟得上
"""
import numpy as np

from common import rot_error

# key: (中文名, 单位, 及格线, 方向, 来源)。及格线为 None 的只做参考，不算及格与否
METRICS = {
    "static_pos_mm":     ("静止位置误差",        "mm",    0.5,  "<",  "S1"),
    "static_ori_deg":    ("静止姿态误差",        "°",     0.2,  "<",  "S1"),
    "drift_deg_min":     ("自运动漂移",          "°/min", 0.5,  "<",  "S1"),
    "push_dev_mm":       ("推 10 N 的最大偏移",  "mm",    None, "<",  "S1"),
    "push_residual_mm":  ("推完 3.8 s 后的残差", "mm",    None, "<",  "S1"),
    "track_rms_mm":      ("跟踪位置误差 RMS",    "mm",    2.0,  "<",  "S3–S5 最差"),
    "track_max_mm":      ("跟踪位置误差 max",    "mm",    5.0,  "<",  "S3–S5 最差"),
    "track_ori_rms_deg": ("跟踪姿态误差 RMS",    "°",     1.0,  "<",  "S3–S5 最差"),
    "settle_s":          ("阶跃调节时间",        "s",     0.5,  "<",  "S2 最差"),
    "overshoot_pct":     ("阶跃超调",            "%",     5.0,  "<",  "S2 最差"),
    "tau_peak_pct":      ("力矩峰值 / 上限",     "%",     70.0, "<",  "全部"),
    "sat_pct":           ("力矩饱和时间",        "%",     0.0,  "<=", "全部"),
    "hf_pct":            ("力矩高频(>20 Hz)RMS / 上限", "%", 1.0, "<", "全部"),
    "limit_margin_pct":  ("关节限位余量",        "%",     10.0, ">",  "全部"),
    "cyclic_deg":        ("循环漂移（6 圈）",    "°",     1.0,  "<",  "S6"),
    "robust_ratio":      ("鲁棒性退化比",        "×",     2.0,  "<",  "S7 最差"),
    "comp_p99_us":       ("计算时间 p99（Python）", "µs", 300., "<",  "S3 单进程计时"),
}
# S5 也算跟踪：否则调参会学会"在限位附近干脆不跟目标"来换限位余量
TRACK_SCENARIOS = ("S3_circle_0.05", "S3_circle_0.10", "S3_circle_0.20", "S3_fig8", "S4_orient", "S5_limits",
                   "S8_wrist_sing", "S9_reach")


def passes(key, value):
    _, _, thr, d, _ = METRICS[key]
    if thr is None or value is None or not np.isfinite(value):
        return None if thr is None else False
    return {"<": value < thr, "<=": value <= thr, ">": value > thr}[d]


def _rms(a):
    return float(np.sqrt(np.nanmean(np.square(a))))


def _ori_err_deg(Rt, R):
    return np.rad2deg([np.linalg.norm(rot_error(a, b)) for a, b in zip(Rt, R)])


def _highpass_rms(x, fc=20.0, dt=1e-3):
    X = np.fft.rfft(x - x.mean(axis=0), axis=0)
    f = np.fft.rfftfreq(len(x), dt)
    X[f < fc] = 0
    return np.sqrt(np.mean(np.fft.irfft(X, n=len(x), axis=0) ** 2, axis=0))


def episode(log, sc) -> tuple[dict, dict]:
    """返回 (指标, 画图用的时间序列)。"""
    t = log["t"]
    pos = np.linalg.norm(log["x_tgt"] - log["x"], axis=1) * 1e3
    ik = np.linalg.norm(log["x_tgt"] - log["x_ref"], axis=1) * 1e3
    ori = _ori_err_deg(log["R_tgt"], log["R"])
    dq = log["q_cmd"] - log["q"]
    Jp = log["J"][:, :3]
    e_arm = np.linalg.norm(np.einsum("nij,nj->ni", Jp[:, :, :7], dq[:, :7]), axis=1) * 1e3
    e_wr = np.linalg.norm(np.einsum("nij,nj->ni", Jp[:, :, 7:], dq[:, 7:]), axis=1) * 1e3
    rng = log["q_hi"] - log["q_lo"]
    margin = np.minimum(log["q"] - log["q_lo"], log["q_hi"] - log["q"]) / rng

    m = dict(
        pos_rms_mm=_rms(pos), pos_max_mm=float(np.nanmax(pos)),
        ori_rms_deg=_rms(ori), ori_max_deg=float(np.nanmax(ori)),
        ik_rms_mm=_rms(ik), servo_arm_rms_mm=_rms(e_arm), servo_wrist_rms_mm=_rms(e_wr),
        tau_peak_pct=float(np.nanmax(np.abs(log["tau_cmd"]) / log["tau_max"]) * 100),
        sat_pct=float(np.mean(np.any(np.abs(log["tau_cmd"]) >= 0.999 * log["tau_max"], axis=1)) * 100),
        hf_pct=float(np.max(_highpass_rms(log["tau"]) / log["tau_max"]) * 100),
        limit_margin_pct=float(np.nanmin(margin) * 100),
        limit_joint=int(np.nanargmin(np.nanmin(margin, axis=0))),
        comp_p99_us=float(np.percentile(log["comp_us"], 99)), comp_max_us=float(np.max(log["comp_us"])),
        stable=bool(np.all(np.isfinite(log["q"])) and np.nanmax(pos) < 100),
        # 奇异诊断（只做参考，不进成绩单）：不加权 J（在 q_ref 上）的最小奇异值；J8 离 0 不到 5° 的时间比例；
        # 关节命令速度峰值 / velocity limit
        sigma_min=float(np.nanmin(np.linalg.svd(log["J"][::10], compute_uv=False)[:, -1])),
        j8_near0_pct=float(np.mean(np.abs(log["q_cmd"][:, 7]) < np.deg2rad(5)) * 100),
        dq_peak_pct=float(np.nanmax(np.abs(log["dq_cmd"]) / log["vmax"]) * 100) if "vmax" in log else float("nan"),
    )

    k = lambda s: int(round(s * 1000))
    info = sc.info
    if sc.kind == "hold":
        a, b = map(k, info["static"])
        m["static_pos_mm"] = float(np.mean(pos[a:b]))
        m["static_ori_deg"] = float(np.mean(ori[a:b]))
        # 自运动漂移：目标不动时 IK 的参考 q_ref 会不会在零空间里乱走（看 q_cmd，不受推动 / 伺服的影响）
        a, b = map(k, info["static"])
        m["drift_deg_min"] = float(np.rad2deg(np.max(np.abs(log["q_cmd"][b - 1] - log["q_cmd"][a]))) / (t[b - 1] - t[a]) * 60)
        p0, p1 = map(k, info["push"])
        m["push_dev_mm"] = float(np.max(pos[p0:]))
        m["push_residual_mm"] = float(pos[-1])
    elif sc.kind == "steps":
        settles, overs, rises = [], [], []
        for s in info["steps"]:
            a, b = s["k0"], s["k1"]
            if s["kind"] == "pos":
                d = s["to"][0] - s["frm"][0]
                mag = np.linalg.norm(d)
                ev = (s["to"][0] - log["x"][a:b]) * 1e3
                along = ev @ (d / mag)
                err, mag_u, band = np.linalg.norm(ev, axis=1), mag * 1e3, max(1.0, 0.02 * mag * 1e3)
            else:
                r = rot_error(s["to"][1], s["frm"][1])
                mag = np.linalg.norm(r)
                ev = np.array([rot_error(s["to"][1], R) for R in log["R"][a:b]])
                along = np.rad2deg(ev @ (r / mag))
                err, mag_u = np.rad2deg(np.linalg.norm(ev, axis=1)), np.rad2deg(mag)
                band = max(0.5, 0.02 * mag_u)
            if mag < 1e-9:
                continue
            outside = np.where(err > band)[0]
            settles.append((outside[-1] + 1) * 1e-3 if len(outside) else 0.0)
            overs.append(max(0.0, -along.min()) / mag_u * 100)
            prog = 1 - along / mag_u
            i10, i90 = np.argmax(prog >= 0.1), np.argmax(prog >= 0.9)
            rises.append((i90 - i10) * 1e-3 if prog.max() >= 0.9 else np.nan)
        m["settle_s"], m["overshoot_pct"], m["rise_s"] = max(settles), max(overs), float(np.nanmean(rises))
    elif sc.kind == "cyclic":
        laps = info["laps"]
        q_l = log["q"][laps[1:-1]] if len(laps) > 2 else log["q"][laps]
        m["cyclic_deg"] = float(np.rad2deg(np.max(np.abs(q_l - q_l[0])))) if len(q_l) > 1 else 0.0

    # dashboard 比较页用的时间序列（100 Hz 就够）：每个信号都有"期望"和"实际"
    ds = slice(None, None, 10)
    R0 = log["R_tgt"][0]
    rotvec = lambda Rs: np.rad2deg([rot_error(R, R0) for R in Rs])     # 相对起始目标姿态，绕世界 x/y/z 转了多少度
    series = dict(t=t[ds], pos=pos[ds], ori=ori[ds], ik=ik[ds], arm=e_arm[ds], wrist=e_wr[ds],
                  x=log["x"][ds], x_tgt=log["x_tgt"][ds],                       # m
                  r=rotvec(log["R"][ds]), r_tgt=rotvec(log["R_tgt"][ds]),       # °
                  q=log["q"][ds], q_cmd=log["q_cmd"][ds],                       # rad
                  tau=log["tau"][ds], tau_cmd=log["tau_cmd"][ds],               # N·m：实际作用（限幅后）/ 命令（限幅前）
                  tau_max=log["tau_max"], q_lo=log["q_lo"], q_hi=log["q_hi"])
    return m, series


def scorecard(per_scenario: dict, robust_ratio: float | None = None) -> dict:
    """把各场景的指标汇总成 METRICS 里的那些项。"""
    S = per_scenario
    get = lambda name, key: S[name][key] if name in S and key in S[name] else np.nan
    track = [n for n in TRACK_SCENARIOS if n in S]
    allsc = list(S)
    card = {
        "static_pos_mm": get("S1_hold", "static_pos_mm"),
        "static_ori_deg": get("S1_hold", "static_ori_deg"),
        "drift_deg_min": get("S1_hold", "drift_deg_min"),
        "push_dev_mm": get("S1_hold", "push_dev_mm"),
        "push_residual_mm": get("S1_hold", "push_residual_mm"),
        "track_rms_mm": max((S[n]["pos_rms_mm"] for n in track), default=np.nan),
        "track_max_mm": max((S[n]["pos_max_mm"] for n in track), default=np.nan),
        "track_ori_rms_deg": max((S[n]["ori_rms_deg"] for n in track), default=np.nan),
        "settle_s": get("S2_steps", "settle_s"),
        "overshoot_pct": get("S2_steps", "overshoot_pct"),
        "tau_peak_pct": max((S[n]["tau_peak_pct"] for n in allsc), default=np.nan),
        "sat_pct": max((S[n]["sat_pct"] for n in allsc), default=np.nan),
        "hf_pct": max((S[n]["hf_pct"] for n in allsc), default=np.nan),
        "limit_margin_pct": min((S[n]["limit_margin_pct"] for n in allsc), default=np.nan),
        "cyclic_deg": get("S6_cyclic", "cyclic_deg"),
        "robust_ratio": robust_ratio if robust_ratio is not None else np.nan,
        "comp_p99_us": max((S[n]["comp_p99_us"] for n in allsc), default=np.nan),
    }
    return {k: float(v) for k, v in card.items()}


def cost(card: dict, keys=None) -> float:
    """调参用的标量代价：每项 (指标 / 及格线)² 求和（每项封顶 100）。及格的项贡献 < 1。"""
    total = 0.0
    for key in keys or METRICS:
        _, _, thr, d, _ = METRICS[key]
        v = card.get(key, np.nan)
        if thr is None:
            continue
        if not np.isfinite(v):
            total += 100
            continue
        if d == ">":
            b = thr / max(v, 1e-6)
        elif thr == 0:
            b = v                                    # 饱和时间：0% 时为 0，1% 时为 1
        else:
            b = v / thr
        total += min(b * b, 100.0)
    return total
