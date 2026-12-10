"""
A2a 的 C++ 版本：和 controllers/qp.py 同样的两级 QP（第 1 级 TCP task + 盒约束；第 2 级 null-space task，
等式约束 J·dq = J·dq₁ 保证不影响 TCP），整个 update() 在 C++ 里跑（cpp/src/qp_controller.cpp，直接调 DAQP 的
C 库，不经过 qpsolvers）。参数名和 DEFAULTS 与 qp.py 相同；cpp/tests/compare_with_python.py 逐 tick 核对。

    python benchmark.py -c qp,controllers/qp_cpp.py --params qp=results/tuned/qp.json controllers/qp_cpp.py=results/tuned/qp.json
"""
import numpy as np

from controllers._cpp_base import CppIKController, cpp


class Controller(CppIKController):
    name = "qp_cpp"
    _cls = cpp.QpController
    DEFAULTS = cpp.QpController.defaults()

    @property
    def n_fail(self):
        """DAQP 失败、用无约束解兜底的次数（和 qp.py 的 n_fail 一样）。"""
        return self._c.n_fail

    @property
    def n_fail_null(self):
        """第 2 个 QP（null-space）失败、退回第 1 个 QP 结果的次数（和 qp.py 的 n_fail_null 一样）。"""
        return self._c.n_fail_null

    # 奇异处理（和 qp.py 同名）：上一个 tick 的 σ_min、ℓ（打开时才算，否则 NaN）、λ²；ℓ_min；posture 目标
    @property
    def sigma_min(self):
        return self._c.last_sigma_min

    @property
    def ell(self):
        return self._c.last_manip

    @property
    def lam2(self):
        return self._c.last_lambda2

    @property
    def ell_min(self):
        return self._c.manip_min

    @property
    def q_post(self):
        return self._c.q_post.copy()

    def manipulability(self, J):
        return self._c.manipulability(np.asarray(J, float))
