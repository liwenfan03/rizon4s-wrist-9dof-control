"""
C++ controller 和 Python 参考实现的逐 tick 等价性测试。

闭环由 Python controller + SimBackend 驱动；每个 tick 把同一个 state / target 也喂给 C++ controller
（同一组参数，C++ 自己积分自己的 q_ref，不做同步），比较 q_des / dq_des / tau_ff（以及 x、J）。

    ~/arm-env/bin/python cpp/tests/compare_with_python.py                       # tuned 参数，mount 0
    ~/arm-env/bin/python cpp/tests/compare_with_python.py --mount 0,90 --default-params
    ~/arm-env/bin/python cpp/tests/compare_with_python.py --dump-targets /tmp/targets.bin   # 给 bench_tick --replay 用

预期：DLS ~1e-12（只差浮点舍入）；QP 也是舍入级，因为 C++ 和 Python 调的是同一个 DAQP 0.12.0 C 代码、
同样冷启动，只有 H、f 的舍入差会传进去。超过 --tol-dls / --tol-qp 时退出码为 1。
"""
import argparse
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import scenarios  # noqa: E402
from controllers import load_params, make_controller  # noqa: E402
from sim_backend import SimBackend, SimConfig  # noqa: E402

SCENARIOS = ("S2_steps", "S3_circle_0.10", "S3_fig8", "S4_orient", "S5_limits", "S6_cyclic")
PAIRS = {"dls": ("dls", "controllers/dls_cpp.py"), "qp": ("qp", "controllers/qp_cpp.py")}
KEYS = ("q_des", "dq_des", "tau_ff", "x", "J")


def run_job(job):
    py_name, cpp_path = PAIRS[job["ctrl"]]
    py = make_controller(py_name, job["mount"], "none", job["params"])
    cc = make_controller(str(ROOT / cpp_path), job["mount"], "none", job["params"])
    assert py.p == cc.p, f"参数不一致：{py.p} vs {cc.p}"
    p0, R0 = py.fk(py.q_rest)
    sc = scenarios.build(job["scenario"], p0, R0)
    backend = SimBackend(SimConfig(mount=job["mount"]))
    worst = {k: (0.0, -1) for k in KEYS}
    scale = dict(q_des=0.0, dq_des=0.0, tau_ff=0.0)
    for k in range(sc.N):                       # 和 runner.tick 相同的顺序
        target = sc.target(k)
        backend.set_force(sc.force[k])
        state = backend.read_state()
        a = py.update(state, target)
        b = cc.update(state, target)
        diffs = dict(q_des=np.abs(a.q_des - b.q_des).max(), dq_des=np.abs(a.dq_des - b.dq_des).max(),
                     tau_ff=np.abs(a.tau_ff - b.tau_ff).max(), x=np.abs(py.x - cc.x).max(),
                     J=np.abs(py.J - cc.J).max())
        for key, v in diffs.items():
            if not v <= worst[key][0]:          # 也能抓到 NaN
                worst[key] = (float(v), k)
        scale["q_des"] = max(scale["q_des"], np.abs(a.q_des).max())
        scale["dq_des"] = max(scale["dq_des"], np.abs(a.dq_des).max())
        scale["tau_ff"] = max(scale["tau_ff"], np.abs(a.tau_ff).max())
        backend.send_command(a)
        backend.step()
    return dict(job, N=sc.N, worst=worst, scale=scale, model_file=cc.model_file,
                n_fail=(getattr(py, "n_fail", 0), getattr(cc, "n_fail", 0)))


def dump_targets(path: Path, names, mount="0"):
    """把场景的目标序列拼起来存成 bench_tick --replay 的二进制格式。"""
    py = make_controller("dls", mount, "none")
    p0, R0 = py.fk(py.q_rest)
    rows = []
    for n in names:
        sc = scenarios.build(n, p0, R0)
        rows.append(np.hstack([sc.pos, sc.rot.reshape(-1, 9), sc.vel, sc.omega]))
    data = np.ascontiguousarray(np.vstack(rows), dtype=np.float64)
    with open(path, "wb") as f:
        f.write(struct.pack("<q", len(data)))
        f.write(data.tobytes())
    print(f"→ {path}：{len(data)} 个目标（{', '.join(names)}）")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-c", "--controllers", default="dls,qp")
    ap.add_argument("-s", "--scenarios", default=",".join(SCENARIOS))
    ap.add_argument("--mount", default="0", help="0、90 或 0,90")
    ap.add_argument("--params-dls", default=str(ROOT / "results/tuned/dls.json"))
    ap.add_argument("--params-qp", default=str(ROOT / "results/tuned/qp.json"))
    ap.add_argument("--default-params", action="store_true", help="不用 tuned 参数，用 DEFAULTS")
    ap.add_argument("--tol-dls", type=float, default=1e-9)
    ap.add_argument("--tol-qp", type=float, default=1e-6)
    ap.add_argument("--workers", type=int)
    ap.add_argument("--dump-targets", type=Path, help="只导出目标序列给 bench_tick，不跑比较")
    args = ap.parse_args()

    names = args.scenarios.split(",")
    if args.dump_targets:
        dump_targets(args.dump_targets, names)
        return
    params = {"dls": {} if args.default_params else load_params(args.params_dls),
              "qp": {} if args.default_params else load_params(args.params_qp)}
    jobs = [dict(ctrl=c, mount=m, scenario=s, params=params[c])
            for m in args.mount.split(",") for c in args.controllers.split(",") for s in names]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(run_job, jobs))

    tol = {"dls": args.tol_dls, "qp": args.tol_qp}
    ok = True
    print(f"\nparams: {'DEFAULTS' if args.default_params else 'results/tuned/*.json'}；用时 {time.perf_counter() - t0:.0f} s\n")
    print("| mount | controller | scenario | ticks | max|Δq_des| (rad) | max|Δdq_des| (rad/s) | max|Δtau_ff| (N·m) "
          "| max|Δx| (m) | max|ΔJ| | n_fail py/cpp |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in res:
        w = r["worst"]
        bad = max(w["q_des"][0], w["dq_des"][0], w["tau_ff"][0]) > tol[r["ctrl"]] or not np.isfinite(w["q_des"][0])
        ok &= not bad
        cells = " | ".join(f"{w[k][0]:.2e}" + (f" @{w[k][1]}" if k in ("q_des", "dq_des", "tau_ff") else "")
                           for k in KEYS)
        print(f"| {r['mount']} | {r['ctrl']} | {r['scenario']} | {r['N']} | {cells} | "
              f"{r['n_fail'][0]}/{r['n_fail'][1]} |" + ("  ← 超过容差" if bad else ""))
    print("\n（@k = 出现最大差的 tick）  C++ 用的模型文件：" + ", ".join(sorted({Path(r['model_file']).name for r in res})))
    print("参考量级：" + ", ".join(f"{r['ctrl']}/{r['scenario']}: |dq|≤{r['scale']['dq_des']:.2f}, |τ|≤{r['scale']['tau_ff']:.1f}"
                              for r in res if r["mount"] == args.mount.split(",")[0] and r["scenario"] == "S5_limits"))
    print("\n结论：" + ("全部在容差内 ✓" if ok else "有超过容差的项 ✗"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
