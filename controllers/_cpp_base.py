"""
C++ controller（cpp/ 里的 armctrl_cpp 模块）的公共 Python 外壳，dls_cpp.py / qp_cpp.py 继承它。

接口和 controllers/base.py 的 IKController 一样（update / reset / fk / q_ref / dq_prev / x / R / J / compute_us / p ...），
所以 benchmark.py、runner.py、run.py 可以直接用：

    python benchmark.py -c qp,controllers/qp_cpp.py --params qp=results/tuned/qp.json controllers/qp_cpp.py=results/tuned/qp.json

区别只有一个：整个 update() 在 C++ 里跑，compute_us 是 C++ 内部计时（不含 Python 调用开销）。

先编译：cmake -S cpp -B cpp/build -DPython_EXECUTABLE=$(which python) && cmake --build cpp/build -j
模块默认在 cpp/build/ 里找，也可以用环境变量 ARMCTRL_CPP_BUILD 指定目录。
"""
import functools
import os
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

from common import CONTROL_DT, JointCommand, JointState, TaskTarget
from robot_model import MODEL_DIR, MOUNTS

ROOT = Path(__file__).resolve().parents[1]


def _import_module():
    try:
        import armctrl_cpp
        return armctrl_cpp
    except ImportError:
        pass
    build = Path(os.environ.get("ARMCTRL_CPP_BUILD", ROOT / "cpp" / "build"))
    sys.path.insert(0, str(build))
    try:
        import armctrl_cpp
    except ImportError as e:
        raise ImportError(f"找不到 armctrl_cpp（在 {build} 里找过）。先编译：\n"
                          f"  cmake -S cpp -B cpp/build -DPython_EXECUTABLE={sys.executable} && cmake --build cpp/build -j"
                          ) from e
    return armctrl_cpp


cpp = _import_module()

# controller 用到的模型内容：运动学、惯量（重力）、限位、TCP site、home 姿态
_COMPARE = ("body_parentid", "body_pos", "body_quat", "body_ipos", "body_iquat", "body_mass", "body_inertia",
            "jnt_type", "jnt_bodyid", "jnt_pos", "jnt_axis", "jnt_range", "site_bodyid", "site_pos", "site_quat",
            "key_qpos")


@functools.lru_cache(maxsize=None)
def _scene(mount: str) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_path(str(MODEL_DIR / f"scene_mount{mount}.xml"))


def _same_model(a: mujoco.MjModel, b: mujoco.MjModel) -> bool:
    if (a.nq, a.nv, a.nbody, a.njnt, a.nsite, a.nkey) != (b.nq, b.nv, b.nbody, b.njnt, b.nsite, b.nkey):
        return False
    if not np.array_equal(a.opt.gravity, b.opt.gravity):
        return False
    if [a.site(i).name for i in range(a.nsite)] != [b.site(i).name for i in range(b.nsite)]:
        return False
    return all(np.array_equal(getattr(a, k), getattr(b, k)) for k in _COMPARE)


def model_file(model: mujoco.MjModel) -> tuple[str, bool]:
    """C++ 要一个文件路径：是标准的 mount 0 / 90 模型就给 MJCF；否则（例如加了工具）存成临时 MJB。
    返回 (路径, 是否临时文件)。"""
    for mount in MOUNTS:
        if _same_model(model, _scene(mount)):
            return str(MODEL_DIR / f"scene_mount{mount}.xml"), False
    fd, path = tempfile.mkstemp(suffix=".mjb", prefix="armctrl_")
    os.close(fd)
    mujoco.mj_saveModel(model, path, None)
    return path, True


class CppIKController:
    name = "cpp"
    _cls = None                     # armctrl_cpp.DlsController / QpController
    DEFAULTS: dict = {}

    def __init__(self, model: mujoco.MjModel, tcp_site: str, params: dict | None = None, dt: float = CONTROL_DT):
        self.model = model
        self.model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.site = model.site(tcp_site).id
        self.tcp_site = tcp_site
        self.dt = dt
        self.p = {**self.DEFAULTS, **(params or {})}
        self.model_file, tmp = model_file(model)
        try:
            self._c = self._cls(self.model_file, tcp_site, {k: float(v) for k, v in self.p.items()}, dt)
        finally:
            if tmp:
                os.unlink(self.model_file)
        self.q_lo, self.q_hi = self._c.q_lo.copy(), self._c.q_hi.copy()
        self.q_rest = self._c.q_rest.copy()
        self.vmax = self._c.vmax.copy()
        self.compute_us = 0.0

    # ------------------------------------------------------------------ 和 IKController 相同的接口
    def reset(self, q):
        self._c.reset(np.asarray(q, float))

    def fk(self, q):
        pos, R = self._c.fk(np.asarray(q, float))
        return pos, np.array(R, order="C")

    def update(self, state: JointState, target: TaskTarget) -> JointCommand:
        c = self._c
        c.update(state.q, target.pos, target.rot, target.vel, target.omega)
        self.compute_us = c.compute_us
        return JointCommand(c.q_des.copy(), c.dq_des.copy(), c.tau_ff.copy())

    @property
    def q_ref(self):
        return self._c.q_ref.copy() if self._c.has_ref else None

    @q_ref.setter
    def q_ref(self, q):
        if q is None:
            self._c.clear()
        else:
            self._c.set_q_ref(np.asarray(q, float))

    @property
    def dq_prev(self):
        return self._c.dq_prev.copy()

    @property
    def v_prev(self):
        return self._c.v_prev.copy()

    @property
    def x(self):
        return self._c.x.copy()

    @property
    def R(self):
        return np.array(self._c.R, order="C")

    @property
    def J(self):
        return np.array(self._c.J, order="C")
