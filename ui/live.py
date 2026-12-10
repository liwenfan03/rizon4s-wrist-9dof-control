"""
run.py 的实时通道（只监听 127.0.0.1，默认端口 8781）。网页不直接连这里，由 dashboard（ui/server.py）转发。

    GET  /live?since=SEQ      → {seq, info, rows}：SEQ 之后的新数据（每行 = 10 ms 的一个样本），
                                一次最多 1500 行、从旧到新；seq = 最后一行的编号，网页下次从这里接着要（不会漏行）。
                                info.session 每次启动 run.py 都不同：网页看到它变了就清空历史。
    POST /cmd                 → 网页发来的命令，放进队列，run.py 主循环每帧取一次
         {"action": "switch",   "controller": "qp", "params": "results/tuned/qp.json"}   换 controller（不用关窗口）
         {"action": "scenario", "scenario": "S3_fig8", "loop": true}                     换场景（"" = 拖动模式）
         {"action": "reset"}                                                              从头开始

POST 只收 Content-Type: application/json（别的网页没法跨站偷偷发命令）；GET 不带 CORS 头（别的网页读不到数据）。
命令里的 controller 名字 / 参数文件在 run.py 里还会再校验一次（controllers.check_name / check_params_path）。
"""
import json
import math
import secrets
import threading
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np

ACTIONS = ("switch", "scenario", "reset")


def _clean(v):
    if isinstance(v, dict):
        return {k: _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, np.ndarray)):
        return [_clean(x) for x in (v.tolist() if isinstance(v, np.ndarray) else v)]
    if isinstance(v, (float, np.floating)):
        v = float(v)
        return round(v, 5) if math.isfinite(v) else None
    if isinstance(v, np.integer):
        return int(v)
    return v


class LiveServer:
    def __init__(self, port=8781, info=None, keep=6000):
        self.info = _clean(dict(info or {}))
        self.info["session"] = secrets.token_hex(4)
        self.rows = deque(maxlen=keep)
        self.seq = 0
        self.lock = threading.Lock()
        self.commands = deque()
        live = self

        class Handler(BaseHTTPRequestHandler):
            def _json(self, obj, code=200):
                body = json.dumps(obj, ensure_ascii=False).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                u = urlparse(self.path)
                if u.path != "/live":
                    return self._json(dict(error="not found"), 404)
                try:
                    since = int(parse_qs(u.query).get("since", ["-1"])[0])
                except ValueError:
                    since = -1
                with live.lock:
                    rows = [r for r in live.rows if r["seq"] > since] if since <= live.seq else list(live.rows)
                    rows = rows[:1500]
                    out = dict(seq=rows[-1]["seq"] if rows else live.seq, info=live.info, rows=rows)
                return self._json(out)

            def do_POST(self):
                if urlparse(self.path).path != "/cmd":
                    return self._json(dict(error="not found"), 404)
                if not self.headers.get("Content-Type", "").startswith("application/json"):
                    return self._json(dict(error="Content-Type 必须是 application/json"), 415)
                n = int(self.headers.get("Content-Length", 0))
                if n > 10000:
                    return self._json(dict(error="too large"), 413)
                try:
                    cmd = json.loads(self.rfile.read(n) or b"{}")
                except json.JSONDecodeError:
                    return self._json(dict(error="bad json"), 400)
                if not isinstance(cmd, dict) or cmd.get("action") not in ACTIONS:
                    return self._json(dict(error=f"action 只能是 {ACTIONS}"), 400)
                live.commands.append(cmd)
                return self._json(dict(ok=True))

            def log_message(self, *a):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def push(self, **row):
        with self.lock:
            self.seq += 1
            row = _clean(row)
            row["seq"] = self.seq
            self.rows.append(row)

    def set_info(self, **kw):
        with self.lock:
            self.info.update(_clean(kw))

    def pop_commands(self):
        out = []
        while self.commands:
            out.append(self.commands.popleft())
        return out

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()
