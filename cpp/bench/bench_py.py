"""
从 Python 调 C++ controller 的计时（对照 bench_tick 的纯 C++ 数字和 Python 参考实现）。

每个 controller 回放同一段目标序列（S2–S6 拼起来，循环使用），不带 plant（update 只在第一个 tick 用测量值，
之后积分自己的 q_ref，所以计算量和闭环完全一样）。每种测法重复 --repeat 次，取 p99 最好的一次。

    ~/arm-env/bin/python cpp/bench/bench_py.py                 # 默认 100k tick，3 次
    ~/arm-env/bin/python cpp/bench/bench_py.py --ticks 200000 --skip-python

测法：
  cpp internal   C++ update() 内部的 steady_clock 计时（= wrapper 的 compute_us）
  pybind raw     Python 里直接调 armctrl_cpp 对象的 update(q, pos, rot, vel, omega)，perf_counter_ns 包住
  wrapper        controllers/*_cpp.py 的 Controller.update(state, target)（含构造 JointCommand 和 3 次 copy）
  python ref     controllers/{dls,qp}.py 的 update(state, target)
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import scenarios  # noqa: E402
from common import JointState  # noqa: E402
from controllers import load_params, make_controller  # noqa: E402

SCEN = ("S2_steps", "S3_circle_0.10", "S3_fig8", "S4_orient", "S5_limits", "S6_cyclic")


def targets(ctrl):
    p0, R0 = ctrl.fk(ctrl.q_rest)
    out = []
    for n in SCEN:
        sc = scenarios.build(n, p0, R0)
        out += [sc.target(k) for k in range(sc.N)]
    return out


def stats(a):
    a = np.asarray(a)
    return dict(median=np.median(a), p99=np.percentile(a, 99), p999=np.percentile(a, 99.9), max=a.max())


def run(kind, ctrl, T, ticks):
    ctrl.q_ref = None
    q = ctrl.q_rest.copy()
    zero = np.zeros(9)
    wall, internal = np.empty(ticks), np.empty(ticks)
    pc = time.perf_counter_ns
    n = len(T)
    if kind == "pybind raw":
        c = ctrl._c
        for k in range(ticks):
            t = T[k % n]
            t0 = pc()
            c.update(q, t.pos, t.rot, t.vel, t.omega)
            wall[k] = (pc() - t0) * 1e-3
            internal[k] = c.compute_us
    else:
        state = JointState(0.0, q, zero, zero)
        for k in range(ticks):
            t = T[k % n]
            t0 = pc()
            ctrl.update(state, t)
            wall[k] = (pc() - t0) * 1e-3
            internal[k] = ctrl.compute_us
    return stats(wall), stats(internal)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticks", type=int, default=100_000)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--mount", default="0")
    ap.add_argument("--skip-python", action="store_true", help="不测 Python 参考实现（它慢）")
    args = ap.parse_args()

    rows = []
    for name in ("dls", "qp"):
        params = load_params(str(ROOT / f"results/tuned/{name}.json"))
        cc = make_controller(str(ROOT / f"controllers/{name}_cpp.py"), args.mount, "none", params)
        T = targets(cc)
        cases = [("cpp internal", cc), ("pybind raw", cc), ("wrapper", cc)]
        if not args.skip_python:
            cases.append(("python ref", make_controller(name, args.mount, "none", params)))
        for kind, ctrl in cases:
            best = None
            for _ in range(args.repeat):
                wall, internal = run("pybind raw" if kind == "cpp internal" else kind, ctrl, T, args.ticks)
                s = internal if kind == "cpp internal" else wall
                if best is None or s["p99"] < best["p99"]:
                    best = s
            rows.append((name, kind, best))
            print(f"{name:4s} {kind:13s} median {best['median']:7.2f}  p99 {best['p99']:7.2f}  "
                  f"p99.9 {best['p999']:7.2f}  max {best['max']:8.2f} µs", flush=True)
    print(f"\n{args.ticks} tick × {args.repeat} 次，取 p99 最好的一次；目标 = {' + '.join(SCEN)}（循环）")


if __name__ == "__main__":
    main()
