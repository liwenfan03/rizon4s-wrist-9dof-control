"""
评价体系的本地 dashboard。

    python ui/server.py                 # → http://127.0.0.1:8780 （自动打开浏览器；--no-browser 不打开）

功能：
  实时仿真  选 controller / 参数 / 场景，打开 MuJoCo 窗口；网页实时画期望 vs 实际曲线；不关窗口就能换 controller、换场景
           （网页 → 本服务 /api/live* → run.py 的实时通道 127.0.0.1:8781，见 ui/live.py）
  比较     选一个场景 + 一个信号（TCP 位置 / 姿态 / 关节角 / 关节力矩 / 误差），期望曲线和每个 controller 的实际曲线叠在一起；
           下面一张简表：这个场景里每个 controller 的误差、力矩、限位余量，及格 ✓ 不及格 ✗
  成绩单   全部 15 项指标 + 鲁棒性（读 results/<tag>/ 里 benchmark.py 写的 metrics.json、meta.json、series.npz）
  benchmark / 调参   在网页里发起 benchmark.py / tune.py，看进度和日志

只监听 127.0.0.1；网页发来的参数逐项校验（controller 名、参数文件必须在 results/ 里、SimConfig 字段……），
用参数列表启动子进程，不经过 shell。标准库实现，不需要额外安装。
"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections import deque
from dataclasses import fields
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT))

import metrics                                   # noqa: E402
import scenarios                                 # noqa: E402
from benchmark import CALIB, PERTURB, ROBUST_SCENARIOS   # noqa: E402
from common import JOINT_NAMES                   # noqa: E402
import controllers                               # noqa: E402
from sim_backend import SimConfig                # noqa: E402

LIVE_URL = "http://127.0.0.1:8781"               # run.py 的实时通道（hightorque_s2 的 live 窗口用 8765，不冲突）
TAG_RE = re.compile(r"^[A-Za-z0-9_\-]{1,40}$")
VAL_RE = re.compile(r"^[A-Za-z0-9_.,\-+]{1,80}$")
CTYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
          ".css": "text/css; charset=utf-8", ".png": "image/png", ".svg": "image/svg+xml"}


# ---------------------------------------------------------------- 工具
def clean(o):
    """JSON 里不能有 NaN / Infinity：NaN → null，±inf → "inf" / "-inf"。"""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (float, np.floating)):
        o = float(o)
        if math.isnan(o):
            return None
        if math.isinf(o):
            return "inf" if o > 0 else "-inf"
        return o
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    return o


def controllers_available():
    return controllers.available()


def param_files():
    return sorted(str(p.relative_to(ROOT)) for p in RESULTS.rglob("*.json")
                  if p.name not in ("metrics.json", "meta.json"))


def param_sims():
    """参数文件是在什么仿真配置下调出来的（tune.py 存的 "sim"），网页选参数时自动把 wrist 增益填成配套的。"""
    out = {}
    for f in param_files():
        try:
            sim = json.loads((ROOT / f).read_text()).get("sim") or {}
        except (OSError, ValueError, AttributeError):
            continue
        out[f] = {k: str(v) for k, v in sim.items()} if isinstance(sim, dict) else {}
    return out


check_controller = controllers.check_name
check_params = controllers.check_params_path


def check_sim(sim: dict):
    names = {f.name for f in fields(SimConfig)}
    out = {}
    for k, v in (sim or {}).items():
        v = str(v).strip()
        if not v:
            continue
        if k not in names:
            raise ValueError(f"SimConfig 没有字段 {k}")
        if not VAL_RE.match(v):
            raise ValueError(f"{k} 的值不合法：{v}")
        out[k] = v
    SimConfig().override(**out)                  # 类型不对会在这里报错
    return out


def run_meta(tag_dir: Path):
    m = tag_dir / "meta.json"
    if m.exists():
        meta = json.loads(m.read_text())
    else:                                        # 旧的 run 没有 meta.json
        meta = dict(controllers=list(json.loads((tag_dir / "metrics.json").read_text())), sim={}, params={},
                    date=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime((tag_dir / "metrics.json").stat().st_mtime)))
    meta["tag"] = tag_dir.name
    meta["has_series"] = (tag_dir / "series.npz").exists()
    meta["mtime"] = (tag_dir / "metrics.json").stat().st_mtime
    return meta


_npz_cache = {}


def load_series(tag, ctrl, scenario):
    path = RESULTS / tag / "series.npz"
    key = (str(path), path.stat().st_mtime)
    if key not in _npz_cache:
        _npz_cache.clear()
        _npz_cache[key] = dict(np.load(path))
    z = _npz_cache[key]
    pre = f"{ctrl}|{scenario}|"
    out = {k[len(pre):]: z[k] for k in z if k.startswith(pre)}
    return {k: np.round(v, 6 if k in ("x", "x_tgt", "q", "q_cmd") else 4) for k, v in out.items()}   # JSON 小一半


# ---------------------------------------------------------------- 子进程任务
class Job:
    _next = 1

    def __init__(self, kind, argv, info):
        self.id, Job._next = Job._next, Job._next + 1
        self.kind, self.argv, self.info = kind, argv, info
        self.log = deque(maxlen=400)
        self.progress = None
        self.status, self.rc = "running", None
        self.started, self.ended = time.time(), None
        env = dict(os.environ, PYTHONUNBUFFERED="1")     # 子进程的 print 立刻出现在日志里
        self.proc = subprocess.Popen(argv, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, bufsize=1, env=env)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            line = line.rstrip()
            m = re.match(r"PROGRESS (\d+)/(\d+)", line)
            if m:
                self.progress = [int(m.group(1)), int(m.group(2))]
                continue
            m = re.match(r"round (\d+):", line)
            if m and self.kind == "tune":
                self.progress = [int(m.group(1)) + 1, self.info.get("rounds", 2) + 1]
            self.log.append(line)
        self.rc = self.proc.wait()
        self.ended = time.time()
        if self.status == "running":
            self.status = "done" if self.rc == 0 else "failed"

    def stop(self):
        if self.proc.poll() is None:
            self.status = "stopped"
            self.proc.terminate()

    def to_dict(self):
        return dict(id=self.id, kind=self.kind, status=self.status, rc=self.rc, progress=self.progress,
                    started=self.started, ended=self.ended, info=self.info, log=list(self.log)[-60:],
                    cmd=" ".join(Path(a).name if i == 0 else a for i, a in enumerate(self.argv)))


JOBS: dict[int, Job] = {}


def python_for_viewer():
    if sys.platform == "darwin":                 # macOS 的 MuJoCo viewer 必须用 mjpython
        mj = Path(sys.executable).with_name("mjpython")
        if not mj.exists():
            raise ValueError("找不到 mjpython（macOS 上 viewer 需要它）")
        return str(mj)
    return sys.executable


def start_job(req: dict) -> Job:
    kind = req.get("kind")
    sim = check_sim(req.get("sim", {}))
    sim_args = [f"{k}={v}" for k, v in sim.items()]
    if kind == "benchmark":
        ctrls = [check_controller(c) for c in req.get("controllers", [])]
        if not ctrls:
            raise ValueError("至少选一个 controller")
        tag = req.get("tag") or time.strftime("run_%m%d_%H%M%S")
        if not TAG_RE.match(tag):
            raise ValueError("tag 只能用字母、数字、_ 和 -")
        argv = [sys.executable, "benchmark.py", "-c", ",".join(ctrls), "--tag", tag]
        params = [f"{c}={check_params(p)}" for c, p in (req.get("params") or {}).items() if c in ctrls and p]
        if params:
            argv += ["--params", *params]
        if sim_args:
            argv += ["--sim", *sim_args]
        if not req.get("robust", True):
            argv.append("--no-robust")
        return Job(kind, argv, dict(tag=tag, controllers=ctrls))
    if kind == "tune":
        c = check_controller(req.get("controller", ""))
        n, rounds = int(req.get("n", 40)), int(req.get("rounds", 2))
        if not (4 <= n <= 400 and 0 <= rounds <= 6):
            raise ValueError("n 要在 4–400，rounds 在 0–6")
        name = req.get("out") or c.replace("controllers/", "").replace(".py", "")
        if not TAG_RE.match(name):
            raise ValueError("输出文件名只能用字母、数字、_ 和 -")
        out = f"results/tuned/{name}.json"
        argv = [sys.executable, "tune.py", "-c", c, "--n", str(n), "--rounds", str(rounds), "--out", out]
        if sim_args:
            argv += ["--sim", *sim_args]
        return Job(kind, argv, dict(controller=c, out=out, rounds=rounds))
    if kind == "viewer":
        for j in JOBS.values():                  # 同时只开一个 MuJoCo 窗口；等旧的退出，新的才拿得到实时通道端口
            if j.kind == "viewer" and j.proc.poll() is None:
                j.stop()
                try:
                    j.proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    j.proc.kill()
        c = check_controller(req.get("controller", ""))
        page = str(req.get("plot", "6"))
        if page not in ("6", "7", "8", "9", "off"):
            raise ValueError(f"未知曲线页 {page}")
        argv = [python_for_viewer(), "run.py", "-c", c, "--plot", page]
        p = check_params(req.get("params"))
        if p:
            argv += ["--params", p]
        sc = req.get("scenario")
        if sc:
            if sc not in scenarios.ALL:
                raise ValueError(f"未知场景 {sc}")
            argv += ["-s", sc]
            if req.get("loop", True):
                argv.append("--loop")
        if sim_args:
            argv += ["--sim", *sim_args]
        return Job(kind, argv, dict(controller=c, scenario=sc or "拖动"))
    raise ValueError(f"未知任务类型 {kind}")


# ---------------------------------------------------------------- run.py 实时通道（转发）
def live_get(since):
    try:
        with urllib.request.urlopen(f"{LIVE_URL}/live?since={int(since)}", timeout=0.5) as r:
            out = json.loads(r.read())
        out["connected"] = True
        return out
    except (urllib.error.URLError, OSError, ValueError):
        return dict(connected=False)


def live_cmd(req: dict):
    """校验后转发给 run.py。run.py 那边还会再校验一次。"""
    action = req.get("action")
    if action not in ("switch", "scenario", "reset"):
        raise ValueError(f"未知操作 {action}")
    cmd = dict(action=action)
    if action == "switch":
        cmd["controller"] = check_controller(req.get("controller", ""))
        cmd["params"] = check_params(req.get("params")) or ""
    if "scenario" in req:
        sc = req.get("scenario") or ""
        if sc and sc not in scenarios.ALL:
            raise ValueError(f"未知场景 {sc}")
        cmd["scenario"], cmd["loop"] = sc, bool(req.get("loop", True))
    r = urllib.request.Request(f"{LIVE_URL}/cmd", data=json.dumps(cmd).encode(),
                               headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(r, timeout=1.0) as resp:
            return json.loads(resp.read())
    except (urllib.error.URLError, OSError):
        raise ValueError("没有在跑的仿真：先点「打开 MuJoCo 窗口」") from None


# ---------------------------------------------------------------- HTTP
def api_meta():
    order = list(metrics.METRICS)
    return dict(
        metrics={k: dict(label=l, unit=u, thr=t, dir=d, src=s) for k, (l, u, t, d, s) in metrics.METRICS.items()},
        metric_order=order, scenarios=list(scenarios.ALL), track_scenarios=list(metrics.TRACK_SCENARIOS),
        robust_scenarios=list(ROBUST_SCENARIOS), perturb=list(PERTURB), calib=list(CALIB),
        controllers=controllers_available(), param_files=param_files(), param_sims=param_sims(),
        sim_fields={f.name: (",".join(f"{x:g}" for x in f.default) if isinstance(f.default, tuple) else str(f.default))
                    for f in fields(SimConfig)},
        joints=list(JOINT_NAMES), platform=sys.platform,
        controller_files={c: controllers.controller_file(c) for c in controllers_available()},
        matched_gains=_matched_gains())


def _matched_gains():
    """空 EE、ω = 40 rad/s、ζ = 0.7 的 wrist 增益（N·m/rad），运行页的「匹配增益」按钮用。"""
    from robot_model import load_model, wrist_gains
    kp, kd, _ = wrist_gains(load_model())
    return dict(wrist_kp=",".join(f"{x:.4g}" for x in kp), wrist_kd=",".join(f"{x:.4g}" for x in kd))


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body: bytes, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(clean(obj), ensure_ascii=False).encode())

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                return self._send(200, (STATIC / "index.html").read_bytes(), CTYPES[".html"])
            if u.path.startswith("/static/"):
                f = (STATIC / u.path[len("/static/"):]).resolve()
                if STATIC.resolve() not in f.parents or not f.is_file():
                    return self._send(404, b"not found", "text/plain")
                return self._send(200, f.read_bytes(), CTYPES.get(f.suffix, "application/octet-stream"))
            if u.path == "/api/meta":
                return self._json(api_meta())
            if u.path == "/api/runs":
                runs = [run_meta(p.parent) for p in RESULTS.glob("*/metrics.json")]
                return self._json(sorted(runs, key=lambda r: -r["mtime"]))
            if u.path == "/api/run":
                tag = q.get("tag", "")
                if not TAG_RE.match(tag) or not (RESULTS / tag / "metrics.json").exists():
                    return self._json(dict(error=f"没有这个 run：{tag}"), 404)
                return self._json(dict(meta=run_meta(RESULTS / tag),
                                       metrics=json.loads((RESULTS / tag / "metrics.json").read_text())))
            if u.path == "/api/series":
                tag = q.get("tag", "")
                if not TAG_RE.match(tag) or not (RESULTS / tag / "series.npz").exists():
                    return self._json(dict(error="这个 run 没有时间序列（用新版 benchmark.py 重跑一次）"), 404)
                return self._json(load_series(tag, q.get("ctrl", ""), q.get("scenario", "")))
            if u.path == "/api/jobs":
                return self._json([j.to_dict() for j in sorted(JOBS.values(), key=lambda j: -j.id)])
            if u.path == "/api/live":
                try:
                    since = int(q.get("since", "-1"))
                except ValueError:
                    since = -1
                return self._json(live_get(since))
            return self._send(404, b"not found", "text/plain")
        except Exception as e:                   # noqa: BLE001  网页上显示错误，不让 server 挂掉
            return self._json(dict(error=f"{type(e).__name__}: {e}"), 500)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                return self._json(dict(error="Content-Type 必须是 application/json"), 415)   # 挡住别的网页跨站发请求
            n = int(self.headers.get("Content-Length", 0))
            req = json.loads(self.rfile.read(n) or b"{}")
            if u.path == "/api/live/cmd":
                return self._json(live_cmd(req))
            if u.path == "/api/jobs":
                job = start_job(req)
                JOBS[job.id] = job
                return self._json(job.to_dict())
            if u.path == "/api/jobs/stop":
                job = JOBS.get(int(req.get("id", -1)))
                if job:
                    job.stop()
                return self._json(dict(ok=bool(job)))
            return self._send(404, b"not found", "text/plain")
        except ValueError as e:
            return self._json(dict(error=str(e)), 400)
        except Exception as e:                   # noqa: BLE001
            return self._json(dict(error=f"{type(e).__name__}: {e}"), 500)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"dashboard：{url}   （Ctrl+C 退出）")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for j in JOBS.values():
            j.stop()


if __name__ == "__main__":
    main()
