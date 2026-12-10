"""
MuJoCo viewer 窗口里的实时曲线：期望（白线）vs 实际（蓝线），最近 10 秒（横轴 = 窗口打开以来的总时间）。

    panel = PlotPanel(tau_max, R0)
    panel.record(t, target, x, R, q_cmd, q, tau_cmd, tau, torque_mode)   # 每 10 ms 调一次
    viewer.set_figures(panel.figures(viewer.viewport))                   # 每帧调一次
    viewer.set_texts(panel.texts())

在 MuJoCo 窗口里按键切换（0–5 被 viewer 用来开关 geom group，所以从 6 开始）：
    6  TCP 位置 x / y / z + 位置误差
    7  TCP 姿态（绕世界 x / y / z 轴转了多少度，相对起始姿态）+ 姿态误差
    8  关节角 J1–J9：controller 发出的关节角命令 vs 实际关节角
    9  关节力矩 J1–J9：驱动器的力矩命令（限幅前）vs 实际作用在关节上的力矩（限幅后）
    再按一次当前页的键：隐藏曲线

MuJoCo 自带的字体只有 ASCII，所以窗口里的文字是英文。
"""
import mujoco
import numpy as np

from common import NJ, rot_error

WINDOW_S = 10.0                 # 横轴显示最近多少秒（长时间轴在网页上）
RATE = 100                      # 记录频率 Hz（1 kHz 控制，每 10 tick 记一次）
CAP = int(WINDOW_S * RATE)      # mjvFigure 每条线最多 mjMAXLINEPNT = 1001 个点
DESIRED = (0.93, 0.93, 0.93)
ACTUAL = (0x33 / 255, 0x8C / 255, 0xED / 255)
JOINT_LABEL = [f"J{i + 1}" for i in range(7)] + ["J8 wrist pitch", "J9 wrist roll"]

# 每个样本存成一行：列的位置
C_T, C_XT, C_X, C_RT, C_R, C_EP, C_EO = 0, 1, 4, 7, 10, 13, 14
C_QC, C_Q, C_TC, C_TA = 15, 15 + NJ, 15 + 2 * NJ, 15 + 3 * NJ
NCOL = 15 + 4 * NJ

PAGES = {   # 按键 → (页名, 简短说明)。蓝线画在白线上面：只看到蓝线 = 实际和期望重合
    "6": ("TCP position", "white = target   blue = actual TCP   (only blue visible = on target)"),
    "7": ("TCP orientation", "rotation about world x/y/z since start   white = target   blue = actual"),
    "8": ("joint angle", "white = joint command from controller   blue = measured joint angle"),
    "9": ("joint torque", "white = torque command (before limit)   blue = applied (after limit; differs only when saturated)"),
}


class PlotPanel:
    def __init__(self, tau_max, R0, page="6"):
        self.tau_max = np.asarray(tau_max, float)
        self.R0 = np.asarray(R0, float)
        self.page = page
        self.buf = np.zeros((CAP, NCOL))
        self.n = 0                      # 已经写了多少行（环形缓冲）
        self.torque_mode = False
        self.header = ""                # 第一行文字：现在的 controller 和场景（run.py 设置）
        self._figs = {k: self._make_page(k) for k in PAGES}

    # ------------------------------------------------------------------ 数据
    def clear(self):
        self.n = 0

    def record(self, t, target, x, R, q_cmd, q, tau_cmd, tau, torque_mode=False):
        if self.n and t < self._rows()[-1, C_T]:          # 时间倒退（不该发生：run.py 传的是总时间）→ 清空
            self.clear()
        row = np.empty(NCOL)
        row[C_T] = t
        row[C_XT:C_XT + 3] = target.pos * 1e3
        row[C_X:C_X + 3] = x * 1e3
        row[C_RT:C_RT + 3] = np.rad2deg(rot_error(target.rot, self.R0))
        row[C_R:C_R + 3] = np.rad2deg(rot_error(R, self.R0))
        row[C_EP] = np.linalg.norm(target.pos - x) * 1e3
        row[C_EO] = np.rad2deg(np.linalg.norm(rot_error(target.rot, R)))
        row[C_QC:C_QC + NJ] = np.rad2deg(q_cmd)
        row[C_Q:C_Q + NJ] = np.rad2deg(q)
        row[C_TC:C_TC + NJ] = tau_cmd
        row[C_TA:C_TA + NJ] = tau
        self.buf[self.n % CAP] = row
        self.n += 1
        self.torque_mode = torque_mode

    def _rows(self):
        if self.n <= CAP:
            return self.buf[:self.n]
        i = self.n % CAP
        return np.concatenate((self.buf[i:], self.buf[:i]))

    # ------------------------------------------------------------------ 按键
    def on_key(self, keycode):
        k = chr(keycode) if 0 <= keycode < 128 else ""
        if k in PAGES:
            self.page = None if self.page == k else k

    # ------------------------------------------------------------------ 画图
    def _make_page(self, key):
        """每一页 = [(MjvFigure, [(列, 颜色)], 最小纵轴跨度, 纵轴从 0 开始?)]"""
        if key in ("6", "7"):
            unit, ct, ca, ce = ("mm", C_XT, C_X, C_EP) if key == "6" else ("deg", C_RT, C_R, C_EO)
            name = "TCP" if key == "6" else "rot about world"
            spans = (2.0, 0.5) if key == "6" else (0.5, 0.2)
            page = [(f"{name} {a} [{unit}]", [(ca + i, ACTUAL), (ct + i, DESIRED)], spans[0], False)
                    for i, a in enumerate("xyz")]
            page.append((f"{'position' if key == '6' else 'orientation'} error [{unit}]", [(ce, ACTUAL)], spans[1], True))
        elif key == "8":
            page = [(f"{JOINT_LABEL[j]} [deg]", [(C_Q + j, ACTUAL), (C_QC + j, DESIRED)], 1.0, False) for j in range(NJ)]
        else:
            page = [(f"{JOINT_LABEL[j]} [N.m]  limit {self.tau_max[j]:.3g}", [(C_TA + j, ACTUAL), (C_TC + j, DESIRED)],
                     0.05 * self.tau_max[j], False) for j in range(NJ)]
        # mjr_figure 倒着画线：第 0 条最后画、在最上面 → 实际值放第 0 条，和期望重合时看到的是蓝线
        return [(_fig(title, [rgb for _, rgb in lines]), lines, span, zero) for title, lines, span, zero in page]

    def figures(self, vp):
        """返回 [(MjrRect, MjvFigure)]，放在 3D 视图的右侧。vp = viewer.viewport。"""
        if self.page is None or vp is None or vp.width < 200:
            return []
        page = self._figs[self.page]
        cols = 1 if len(page) <= 4 else 3
        rows = -(-len(page) // cols)
        W = int(vp.width * (0.34 if cols == 1 else 0.56))
        cw, rh = W // cols, vp.height // rows
        x0 = vp.left + vp.width - W
        data = self._rows()
        t = data[:, C_T]
        t_now = t[-1] if len(t) else 0.0
        out = []
        for i, (fig, lines, min_span, from_zero) in enumerate(page):
            r, c = divmod(i, cols)
            ys = []
            for li, (col, rgb) in enumerate(lines):
                y = data[:, col]
                if self.page == "8" and self.torque_mode and rgb is DESIRED:
                    y = y[:0]           # 力矩控制没有关节角命令（OSC 把 q_ref 记成实测 q），不画白线
                n = len(y)
                fig.linepnt[li] = n
                if n:
                    fig.linedata[li, 0:2 * n:2] = t[:n]
                    fig.linedata[li, 1:2 * n:2] = y
                    ys.append(y)
            _set_range(fig, t_now, ys, min_span, from_zero)
            fig.flg_ticklabel[0] = int(r == rows - 1)          # 只有最下面一行标时间
            out.append((mujoco.MjrRect(x0 + c * cw, vp.bottom + vp.height - (r + 1) * rh, cw, rh), fig))
        return out

    def texts(self):
        keys = "6 TCP pos   7 TCP ori   8 joint angle   9 joint torque   (same key again = hide)"
        head = [self.header] if self.header else []
        if self.page is None:
            return [(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, "\n".join(head + [keys]), "")]
        title, legend = PAGES[self.page]
        lines = head + [f"[{title}]  {legend}", keys]
        if self.page == "8" and self.torque_mode:
            lines.insert(1, "torque-mode controller: no joint angle command, only measured angle is drawn")
        if self.n:
            last = self._rows()[-1]
            lines.append(f"now: position error {last[C_EP]:.2f} mm   orientation error {last[C_EO]:.2f} deg")
        return [(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT, "\n".join(lines), "")]


def _fig(title, colors):
    f = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(f)
    f.title = title
    f.flg_legend = 0
    f.flg_extend = 0
    f.flg_ticklabel[:] = (1, 1)
    f.gridsize[:] = (int(WINDOW_S) + 1, 5)
    f.linewidth = 2.0
    f.figurergba[:] = (0.08, 0.08, 0.10, 0.80)
    f.panergba[:] = (0.0, 0.0, 0.0, 0.55)
    f.gridrgb[:] = (0.35, 0.35, 0.38)
    f.textrgb[:] = (0.92, 0.92, 0.92)
    f.xformat = "%.0f"
    for i, rgb in enumerate(colors):
        f.linergb[i] = rgb
    return f


def _set_range(fig, t_now, ys, min_span, from_zero):
    fig.range[0] = (t_now - WINDOW_S, t_now) if t_now > WINDOW_S else (0, WINDOW_S)
    if not ys:
        fig.range[1] = (0, 1)
        return
    lo = min(float(np.nanmin(y)) for y in ys)
    hi = max(float(np.nanmax(y)) for y in ys)
    if from_zero:
        top = max(hi * 1.15, min_span)
        fig.range[1] = (0, top)
        span = top
    else:
        span = max(hi - lo, min_span) * 1.2
        mid = (hi + lo) / 2
        fig.range[1] = (mid - span / 2, mid + span / 2)
    fig.yformat = "%.2f" if span < 0.5 else "%.1f" if span < 5 else "%.0f"
