"""
自动调权重：黑盒优化（随机搜索 → 在最好的几个附近逐轮缩小范围细化）。
目标函数 = metrics.cost(成绩单)：每项 (指标 / 及格线)² 求和，及格的项贡献 < 1。

    python tune.py -c dls                       → results/tuned/dls.json
    python tune.py -c qp --n 40 --rounds 3
    python tune.py -c qp --sim wrist_kp=48.6,16.2 wrist_kd=1.70,0.566   # 换 plant 配置再调
    python tune.py -c osc --space wn_pos=10,60 wn_ori=10,60            # 改搜索范围

为什么不用梯度 / 神经网络：每次评价是一整段仿真，没有梯度；参数只有 5–6 个，随机搜索 + 局部细化就够，
而且结果可以复现、看得懂。以后参数多了可以换成贝叶斯优化（例如 optuna），接口不变。
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import metrics
from benchmark import run_jobs
from controllers import controller_path, make_controller

ROOT = Path(__file__).resolve().parent
SPACE = {                       # 对数均匀采样的范围
    "K": (5.0, 60.0),           # K_pos = K_ori，1/s
    "w_ori": (0.01, 3.0),       # 姿态 vs 位置
    "w_wrist": (0.03, 30.0),    # wrist 关节代价（arm = 1）
    "lam": (0.003, 0.2),        # 阻尼
    "k_post": (0.1, 10.0),      # posture 增益
}
EXTRA = {"qp": {"k_null_post": (0.05, 3.0),     # null-space posture（第 2 个 QP）
               "vsoft_gain": (2.0, 50.0),       # soft velocity limit：接近 velocity limit 时 cost weight 最多 ×
               "T_smooth": (0.005, 0.3),        # null-space 运动的平滑时间常数 s
               "k_lim": (0.2, 5.0)},            # joint-limit avoidance 强度
         "mink": {"w_post": (1e-5, 1e-1)}}
DROP = {"qp": ("k_post",)}      # qp 的 k_post 只给旧的加权 posture（w_post，默认 0）用，不再调
# 动力学 controller 的参数和 IK 的不一样：整套换掉（K 仍然是参考轨迹的误差增益）
SPACES = {"osc": {"K": (5.0, 60.0), "wn_pos": (10.0, 150.0), "wn_ori": (10.0, 150.0), "zeta": (0.4, 1.5),
                  "wn_null": (0.5, 20.0), "lam": (0.003, 0.2)}}
# S6 必须在里面：不衡量循环漂移的话，调参会把 posture 调得很弱，零空间每圈都漂
SUITE = ("S2_steps", "S3_circle_0.10", "S3_fig8", "S4_orient", "S5_limits", "S6_cyclic")
COST_KEYS = ("track_rms_mm", "track_max_mm", "track_ori_rms_deg", "settle_s", "overshoot_pct",
             "tau_peak_pct", "sat_pct", "hf_pct", "limit_margin_pct", "cyclic_deg")


def to_params(x: dict) -> dict:
    p = dict(x)
    p["K_pos"] = p["K_ori"] = p.pop("K")
    return p


def evaluate(controller, cands, sim):
    jobs = [dict(controller=controller, sim=sim, params=to_params(c), scenario=s, perturb=None, cand=i)
            for i, c in enumerate(cands) for s in SUITE]
    res = run_jobs(jobs)
    out = []
    for i in range(len(cands)):
        card = metrics.scorecard({r["scenario"]: r["metrics"] for r in res if r["cand"] == i})
        out.append((metrics.cost(card, COST_KEYS), card))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--controller", default="dls")
    ap.add_argument("--n", type=int, default=40, help="第一轮随机样本数")
    ap.add_argument("--rounds", type=int, default=2, help="细化轮数（每轮 n/2 个样本）")
    ap.add_argument("--sim", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--space", nargs="*", default=[], help="改搜索范围，例如 wn_pos=10,60 wn_ori=10,60")
    ap.add_argument("--out", help="默认 results/tuned/<controller>.json")
    args = ap.parse_args()
    controller_path(args.controller)
    sim = dict(kv.split("=", 1) for kv in args.sim)
    space = dict(SPACES.get(args.controller) or {**SPACE, **EXTRA.get(args.controller, {})})
    for k in DROP.get(args.controller, ()):
        space.pop(k, None)
    for kv in args.space:
        k, v = kv.split("=", 1)
        space[k] = tuple(float(x) for x in v.split(","))
    names = list(space)
    lo, hi = np.log10([space[k][0] for k in names]), np.log10([space[k][1] for k in names])
    rng = np.random.default_rng(args.seed)

    d = make_controller(args.controller).p                       # 默认值作为第 0 个候选
    default = {k: (d["K_pos"] if k == "K" else d[k]) for k in names}
    cands = [default] + [dict(zip(names, 10 ** rng.uniform(lo, hi))) for _ in range(args.n - 1)]
    history = []
    t0 = time.perf_counter()
    sigma = 0.3                                                   # log10 单位：0.3 ≈ ×2
    for rnd in range(args.rounds + 1):
        res = evaluate(args.controller, cands, sim)
        history += [dict(params=c, cost=r[0], card=r[1], round=rnd) for c, r in zip(cands, res)]
        history.sort(key=lambda h: h["cost"])
        print(f"round {rnd}: {len(cands)} 个候选，最好 cost = {history[0]['cost']:.2f}   "
              f"({time.perf_counter() - t0:.0f} s)  {', '.join(f'{k}={v:.3g}' for k, v in history[0]['params'].items())}")
        if rnd == args.rounds:
            break
        top = [np.log10([h["params"][k] for k in names]) for h in history[:4]]
        cands = [dict(zip(names, 10 ** np.clip(top[i % 4] + rng.normal(0, sigma, len(names)), lo, hi)))
                 for i in range(args.n // 2)]
        sigma /= 2

    best = history[0]
    base = next(h for h in history if h["round"] == 0 and h["params"] == default)
    out = Path(args.out) if args.out else ROOT / "results" / "tuned" / f"{args.controller}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(controller=args.controller, sim=sim, params=to_params(best["params"]),
                                   cost=best["cost"], card=best["card"], default_cost=base["cost"],
                                   default_card=base["card"], suite=SUITE, n_evals=len(history),
                                   history=[dict(params=h["params"], cost=h["cost"]) for h in history]),
                              indent=1, ensure_ascii=False))
    print(f"\n{'指标':22s} {'及格线':>8s} {'默认':>9s} {'调好后':>9s}")
    for k in COST_KEYS:
        label, unit, thr, dr, _ = metrics.METRICS[k]
        print(f"  {label:20s} {dr}{thr:<7g} {base['card'][k]:9.2f} {best['card'][k]:9.2f}")
    print(f"  {'cost':20s} {'':8s} {base['cost']:9.2f} {best['cost']:9.2f}\n→ {out}")


if __name__ == "__main__":
    main()
