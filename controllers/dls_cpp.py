"""
A1 的 C++ 版本：和 controllers/dls.py 同一个算法（加权 DLS + 自适应阻尼 + 零空间 posture / 限位排斥），
整个 update() 在 C++ 里跑（cpp/src/dls_controller.cpp）。参数名和 DEFAULTS 与 dls.py 相同。

    python benchmark.py -c dls,controllers/dls_cpp.py --params dls=results/tuned/dls.json controllers/dls_cpp.py=results/tuned/dls.json
"""
from controllers._cpp_base import CppIKController, cpp


class Controller(CppIKController):
    name = "dls_cpp"
    _cls = cpp.DlsController
    DEFAULTS = cpp.DlsController.defaults()

    @property
    def sigma_min(self):
        """上一个 tick 里 J·Wq^-1/2 的最小奇异值（越小越接近奇异）。"""
        return self._c.last_sigma_min
