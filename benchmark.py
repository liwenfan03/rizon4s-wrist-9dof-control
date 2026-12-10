"""
跑评价体系：controller × 场景（+ 鲁棒性扰动），输出成绩单 results/<tag>/REPORT.md 和图。

    python benchmark.py                                     # dls, qp, mink × 全部场景 + 鲁棒性
    python benchmark.py -c dls -s S3_circle_0.10,S2_steps --no-robust
    python benchmark.py --params dls=results/tuned/dls.json --tag tuned
    python benchmark.py -c qp --sim wrist_kp=73.8,16.5 --tag matched  # 改 SimConfig 的任何字段
    python benchmark.py -c path/to/my_controller.py

所有 run 并行（每个场景一个进程），整套大约 1–2 分钟。
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

import metrics
import scenarios
from controllers import controller_path, load_params, make_controller
from runner import run_episode, start_posture
from sim_backend import SimBackend, SimConfig

ROOT = Path(__file__).resolve().parent
ROBUST_SCENARIOS = ("S3_circle_0.10", "S2_steps")
PERTURB = {                                      # S7：plant 的扰动，controller 不知道
    "wrist 质量 +20%": dict(wrist_mass_scale=1.2),
    "wrist 质量 −20%": dict(wrist_mass_scale=0.8),
    "arm 质量 +10%": dict(arm_mass_scale=1.1),
    "延迟 3 ms": dict(delay_steps=3),
    "编码器噪声": dict(q_noise=1e-4, dq_noise=5e-3, wrist_encoder_bits=14),
    "摩擦 ×2": dict(friction_scale=2.0),
    "转子惯量 ×2": dict(armature_scale=2.0),
    "转子惯量 ×0.5": dict(armature_scale=0.5),
}
CALIB = {"法兰 +39 mm（标定误差）": dict(flange_offset=0.039)}   # 只做参考：IK 闭环在名义模型上，看不到标定误差


# ---------------------------------------------------------------- 单个 run（在子进程里执行）
def run_job(job):
    cfg = SimConfig().override(**job["sim"])
    ctrl = make_controller(job["controller"], cfg.mount, cfg.tool, job["params"], tcp_site=cfg.tcp or None)
    p0, R0 = ctrl.fk(ctrl.q_rest)
    sc = scenarios.build(job["scenario"], p0, R0)
    t0 = time.perf_counter()
    backend = SimBackend(cfg)
    q0 = start_posture(ctrl, p0, R0)
    if q0 is not None:
        backend.reset(q0)
    log = run_episode(ctrl, backend, sc)
    m, series = metrics.episode(log, sc)
    m["wall_s"] = time.perf_counter() - t0
    return dict(job, metrics=m, series=series if job.get("keep_series") else None)


def run_jobs(jobs, workers=None, progress=False):
    workers = workers or min(len(jobs), os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(run_job, j) for j in jobs]
        if progress:                               # UI 读这一行画进度条
            for i, _ in enumerate(as_completed(futs), 1):
                print(f"PROGRESS {i}/{len(futs)}", flush=True)
        return [f.result() for f in futs]


def robust_ratio(nominal: dict, perturbed: dict) -> float:
    """扰动后指标 / 名义指标（跟踪 RMS 和调节时间取较差的）。分母加下限 = 及格线的 25%，避免 0.01→0.03 mm 也算 3 倍。"""
    worst = 1.0
    for sc, key, thr in (("S3_circle_0.10", "pos_rms_mm", 2.0), ("S2_steps", "settle_s", 0.5)):
        a, b = nominal.get(sc), perturbed.get(sc)
        if a is None or b is None:
            continue
        if not b["stable"]:
            return float("inf")
        floor = 0.25 * thr
        worst = max(worst, max(b[key], floor) / max(a[key], floor))
    return worst


def evaluate(controllers, scenario_names, sim, params_by_ctrl, robust=True, keep_series=True, workers=None):
    """返回 {controller: {"scenarios": {...}, "robust": {...}, "card": {...}}} 和原始 job 结果。"""
    jobs = []
    for c in controllers:
        base = dict(controller=c, sim=sim, params=params_by_ctrl.get(c, {}))
        jobs += [dict(base, scenario=s, perturb=None, keep_series=keep_series) for s in scenario_names]
        if robust:
            for name, over in {**PERTURB, **CALIB}.items():
                jobs += [dict(base, sim={**sim, **over}, scenario=s, perturb=name) for s in ROBUST_SCENARIOS]
    res = run_jobs(jobs, workers, progress=True)

    out = {}
    for c in controllers:
        mine = [r for r in res if r["controller"] == c]
        nominal = {r["scenario"]: r["metrics"] for r in mine if r["perturb"] is None}
        rob = {}
        for name in {**PERTURB, **CALIB}:
            pert = {r["scenario"]: r["metrics"] for r in mine if r["perturb"] == name}
            if pert:
                rob[name] = dict(ratio=robust_ratio(nominal, pert), metrics=pert)
        rr = max((v["ratio"] for k, v in rob.items() if k in PERTURB), default=None)
        card = metrics.scorecard(nominal, rr)
        # 并行时进程抢 CPU，计时不准 → 计算时间在主进程里单独跑一次 S3 圆来测
        timing = run_job(dict(controller=c, sim=sim, params=params_by_ctrl.get(c, {}), scenario="S3_circle_0.10"))
        card["comp_p99_us"] = timing["metrics"]["comp_p99_us"]
        out[c] = dict(scenarios=nominal, robust=rob, card=card,
                      series={r["scenario"]: r["series"] for r in mine if r["perturb"] is None and r["series"]})
    return out, res


# ---------------------------------------------------------------- 报告
def fmt(v, nd=2):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "—" if v is None or np.isnan(v) else "∞"
    return f"{v:.{nd}f}"


def write_report(out, outdir: Path, header: str):
    ctrls = list(out)
    L = [f"# Controller benchmark — {outdir.name}", "", header, "", "## 成绩单", "",
         "| 指标 | 来源 | 及格线 | " + " | ".join(ctrls) + " |", "|---|---|---|" + "---|" * len(ctrls)]
    for key, (label, unit, thr, d, src) in metrics.METRICS.items():
        cells = []
        for c in ctrls:
            v = out[c]["card"].get(key, np.nan)
            ok = metrics.passes(key, v)
            mark = "" if ok is None or not np.isfinite(v) and np.isnan(v) else (" ✅" if ok else " ❌")
            cells.append(fmt(v, 3 if abs(v) < 1 else 2) + mark if v == v else "—")
        L.append(f"| {label} ({unit}) | {src} | {'参考' if thr is None else d + ' ' + fmt(thr, 1)} | " + " | ".join(cells) + " |")
    for c in ctrls:
        card = out[c]["card"]
        n_ok = sum(bool(metrics.passes(k, card[k])) for k in card if metrics.METRICS[k][2] is not None and card[k] == card[k])
        n_all = sum(1 for k in card if metrics.METRICS[k][2] is not None and card[k] == card[k])
        L.append(f"\n**{c}**：{n_ok} / {n_all} 项及格")

    L += ["", "## 误差从哪来（RMS，mm）", "",
          "IK = controller 的参考轨迹没到位；arm / wrist 伺服 = 底层驱动器没跟上参考（换算到 TCP）。"
          "OSC 这类力矩 controller 没有关节参考：伺服两列约等于 0（只剩一个 tick 内走过的距离），IK 列是任务参考轨迹的滞后，"
          "TCP 误差里剩下的就是力矩闭环的跟踪误差。", "",
          "| 场景 | controller | TCP 位置 | IK | arm 伺服 | wrist 伺服 | 姿态 RMS (°) | 最差限位余量 | 计算 p99 (µs) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in out[ctrls[0]]["scenarios"]:
        for c in ctrls:
            m = out[c]["scenarios"][s]
            L.append(f"| {s} | {c} | {fmt(m['pos_rms_mm'])} | {fmt(m['ik_rms_mm'])} | {fmt(m['servo_arm_rms_mm'])} | "
                     f"{fmt(m['servo_wrist_rms_mm'])} | {fmt(m['ori_rms_deg'])} | {fmt(m['limit_margin_pct'], 1)}% "
                     f"(J{m['limit_joint'] + 1}) | {fmt(m['comp_p99_us'], 0)} |")

    L += ["", "## 奇异诊断（只做参考）", "",
          "σ_min = 不加权雅可比（q_ref 上，6×9）的最小奇异值，越小越接近奇异（home ≈ 0.16）；"
          "J8 近 0 = |J8| < 5° 的时间比例（J7 ∥ J9，wrist singular alignment）；关节速度峰值 = max |dq_cmd| / velocity limit。", "",
          "| 场景 | controller | σ_min 最小 | J8 近 0 | 关节速度峰值 |", "|---|---|---|---|---|"]
    for s in out[ctrls[0]]["scenarios"]:
        for c in ctrls:
            m = out[c]["scenarios"][s]
            L.append(f"| {s} | {c} | {fmt(m.get('sigma_min'), 3)} | {fmt(m.get('j8_near0_pct'), 0)}% | "
                     f"{fmt(m.get('dq_peak_pct'), 0)}% |")

    if any(out[c]["robust"] for c in ctrls):
        L += ["", "## 鲁棒性（S7）：圆 0.10 m/s 的跟踪 RMS (mm) / 阶跃调节时间 (s) / 退化比", "",
              "| 扰动 | " + " | ".join(ctrls) + " |", "|---|" + "---|" * len(ctrls)]
        nom = "| 名义 | " + " | ".join(
            f"{fmt(out[c]['scenarios'].get('S3_circle_0.10', {}).get('pos_rms_mm'))} / "
            f"{fmt(out[c]['scenarios'].get('S2_steps', {}).get('settle_s'))}" for c in ctrls) + " |"
        L.append(nom)
        for name in {**PERTURB, **CALIB}:
            cells = []
            for c in ctrls:
                r = out[c]["robust"].get(name)
                if not r:
                    cells.append("—")
                    continue
                m = r["metrics"]
                cells.append(f"{fmt(m['S3_circle_0.10']['pos_rms_mm'])} / {fmt(m['S2_steps']['settle_s'])} / "
                             f"{fmt(r['ratio'], 2)}×")
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("\n标定误差那一行不计入退化比：IK 在名义模型上闭环，看不到真实法兰位置，误差只能靠标定消除。")

    for img, cap in (("tracking.png", "跟踪误差"), ("breakdown.png", "误差来源"), ("steps.png", "阶跃响应")):
        if (outdir / img).exists():
            L += ["", f"## {cap}", "", f"![{cap}]({img})"]
    (outdir / "REPORT.md").write_text("\n".join(L) + "\n")


# ---------------------------------------------------------------- 图（颜色：dataviz 参考调色板，已用 validate_palette.js 校验）
CTRL_COLORS = ["#257de0", "#f47230", "#00b894"]          # 槽 1–3：任意两两组合都通过 CVD 校验
PART_COLORS = {"IK": "#f2a600", "arm 伺服": "#ee7fac", "wrist 伺服": "#008a17"}   # 槽 4–6
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def _style(plt):
    for font in ("PingFang SC", "Hiragino Sans GB", "Heiti SC", "Noto Sans CJK SC", "Arial Unicode MS"):
        from matplotlib import font_manager
        if any(font == f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = font
            break
    plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
                         "axes.spines.right": False, "text.color": INK, "axes.unicode_minus": False,
                         "figure.facecolor": "white", "axes.facecolor": "white", "font.size": 10})


def make_plots(out, outdir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _style(plt)
    ctrls = list(out)
    color = {c: CTRL_COLORS[i % 3] for i, c in enumerate(ctrls)}

    def lines(names, key, ylabel, fname, title):
        names = [n for n in names if n in out[ctrls[0]]["series"]]
        if not names:
            return
        fig, axes = plt.subplots(len(names), 1, figsize=(9, 2.3 * len(names) + 0.4), squeeze=False)
        for ax, n in zip(axes[:, 0], names):
            ends = []
            for c in ctrls:
                s = out[c]["series"][n]
                ax.plot(s["t"], s[key], color=color[c], lw=1.5, label=c)
                ends.append([s[key][-1], c, s["t"][-1]])
            ax.set_title(n, loc="left", fontsize=10, color=INK)
            ax.set_ylabel(ylabel)
            ax.set_ylim(bottom=0)
            # 线尾直接标注：按终点值排序，保持最小间距，避免文字叠在一起
            gap = 0.09 * ax.get_ylim()[1]
            ends.sort(key=lambda e: e[0])
            for i in range(1, len(ends)):
                ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
            for y, c, t_end in ends:
                ax.annotate(c, (t_end, y), xytext=(5, 0), textcoords="offset points", color=INK2, fontsize=8,
                            va="center", annotation_clip=False)
        axes[-1, 0].set_xlabel("时间 (s)")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, frameon=False, ncol=len(ctrls), loc="upper right", bbox_to_anchor=(0.99, 0.995),
                   fontsize=9)
        fig.suptitle(title, x=0.01, ha="left", fontsize=12)
        fig.tight_layout(rect=(0, 0, 0.97, 0.985))
        fig.savefig(outdir / fname, dpi=130)
        plt.close(fig)

    lines(("S3_circle_0.10", "S3_circle_0.20", "S3_fig8", "S4_orient", "S5_limits"), "pos", "TCP 误差 (mm)",
          "tracking.png", "TCP 位置误差（真实 TCP vs 目标）")
    lines(("S2_steps",), "pos", "TCP 误差 (mm)", "steps.png", "阶跃：平移 5 cm ×2，旋转 15° ×2（每段 1.5 s）")

    # 误差来源：每个 controller 一个面板，场景 × 三个分量
    names = list(out[ctrls[0]]["scenarios"])
    fig, axes = plt.subplots(1, len(ctrls), figsize=(4.2 * len(ctrls), 0.45 * len(names) + 1.6), sharey=True,
                             squeeze=False)
    y = np.arange(len(names))
    h = 0.26
    for ax, c in zip(axes[0], ctrls):
        S = out[c]["scenarios"]
        for i, (part, key) in enumerate((("IK", "ik_rms_mm"), ("arm 伺服", "servo_arm_rms_mm"),
                                         ("wrist 伺服", "servo_wrist_rms_mm"))):
            ax.barh(y + (i - 1) * h, [S[n][key] for n in names], height=h - 0.04, color=PART_COLORS[part],
                    label=part)
        ax.set_title(c, loc="left", fontsize=11)
        ax.set_xlabel("RMS (mm)")
        ax.grid(axis="y", visible=False)
    axes[0, 0].set_yticks(y, names)
    axes[0, 0].invert_yaxis()
    axes[0, -1].legend(frameon=False, loc="lower right", fontsize=9)
    fig.suptitle("TCP 误差来自哪一层", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    fig.savefig(outdir / "breakdown.png", dpi=130)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--controllers", default="dls,qp,mink")
    ap.add_argument("-s", "--scenarios", default=",".join(scenarios.ALL))
    ap.add_argument("--params", nargs="*", default=[], help="controller=path.json（tune.py 的输出）")
    ap.add_argument("--sim", nargs="*", default=[], help="SimConfig 字段覆盖，例如 tool=none wrist_kp=40,40")
    ap.add_argument("--no-robust", action="store_true")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--workers", type=int)
    args = ap.parse_args()

    ctrls = args.controllers.split(",")
    for c in ctrls:
        controller_path(c)                        # 早点报错
    sim = dict(kv.split("=", 1) for kv in args.sim)
    params = {kv.split("=", 1)[0]: load_params(kv.split("=", 1)[1]) for kv in args.params}
    names = args.scenarios.split(",")

    t0 = time.perf_counter()
    out, _ = evaluate(ctrls, names, sim, params, robust=not args.no_robust, workers=args.workers)
    outdir = ROOT / "results" / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    make_plots(out, outdir)
    header = (f"SimConfig 覆盖：`{sim or '无'}`；参数：" +
              ", ".join(f"{c} = `{params[c]}`" if c in params else f"{c} = 默认" for c in ctrls) +
              f"；用时 {time.perf_counter() - t0:.0f} s")
    write_report(out, outdir, header)
    (outdir / "metrics.json").write_text(json.dumps(
        {c: dict(card=v["card"], scenarios=v["scenarios"],
                 robust={k: dict(ratio=r["ratio"], metrics=r["metrics"]) for k, r in v["robust"].items()})
         for c, v in out.items()}, indent=1, ensure_ascii=False, default=float))

    # dashboard（ui/server.py）用：时间序列（100 Hz）和这次运行的配置
    np.savez_compressed(outdir / "series.npz", **{f"{c}|{s}|{k}": np.asarray(v) for c in ctrls
                                                  for s, ser in out[c]["series"].items() for k, v in ser.items()})
    (outdir / "meta.json").write_text(json.dumps(dict(
        controllers=ctrls, scenarios=names, sim=sim, params={c: params.get(c, {}) for c in ctrls},
        robust=not args.no_robust, seconds=round(time.perf_counter() - t0, 1),
        date=time.strftime("%Y-%m-%d %H:%M:%S"), argv=sys.argv[1:]), indent=1, ensure_ascii=False))

    print(f"\n{header}\n")
    for key, (label, unit, thr, d, _) in metrics.METRICS.items():
        row = "  ".join(f"{fmt(out[c]['card'][key]):>8s}{'' if metrics.passes(key, out[c]['card'][key]) is None else (' ✓' if metrics.passes(key, out[c]['card'][key]) else ' ✗')}" for c in ctrls)
        print(f"  {label:22s} {('' if thr is None else d + str(thr)):>7s}  {row}")
    print(f"\n→ {outdir / 'REPORT.md'}")


if __name__ == "__main__":
    main()
