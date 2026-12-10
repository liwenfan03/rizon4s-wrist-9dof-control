"""
A2a 的 C++ 版本：和 controllers/qp.py 同样的两级 QP（第 1 级 TCP task + 盒约束；第 2 级 null-space task，
等式约束 J·dq = J·dq₁ 保证不影响 TCP），整个 update() 在 C++ 里跑（cpp/src/qp_controller.cpp，直接调 DAQP 的
C 库，不经过 qpsolvers）。参数名和 DEFAULTS 与 qp.py 相同；cpp/tests/compare_with_python.py 逐 tick 核对。

    python benchmark.py -c qp,controllers/qp_cpp.py --params qp=results/tuned/qp.json controllers/qp_cpp.py=results/tuned/qp.json
"""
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
