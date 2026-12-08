"""
按名字或文件路径加载 controller。每个 controller 文件里定义一个 `class Controller(IKController)`。

    make_controller("dls", mount="0", tool="probe")
    make_controller("controllers/qp.py", ...)
    make_controller("path/to/my_new_controller.py", ..., params={"w_wrist": 0.5})
"""
import importlib.util
import json
from pathlib import Path

from robot_model import TCP_SITE, load_model

HERE = Path(__file__).resolve().parent
BUILTIN = {"dls": "dls.py", "qp": "qp.py", "mink": "mink_ik.py"}


def controller_path(name_or_path: str) -> Path:
    if name_or_path in BUILTIN:
        return HERE / BUILTIN[name_or_path]
    p = Path(name_or_path)
    if not p.exists():
        raise FileNotFoundError(f"unknown controller {name_or_path!r}: use one of {list(BUILTIN)} or a .py path")
    return p.resolve()


def load_params(path: str | None) -> dict:
    """读 tune.py 存的 json（{"params": {...}}）或者纯参数字典。"""
    if not path:
        return {}
    obj = json.loads(Path(path).read_text())
    return obj.get("params", obj)


def make_controller(name_or_path: str, mount: str = "0", tool: str = "probe", params: dict | None = None,
                    tcp_site: str | None = None):
    path = controller_path(name_or_path)
    spec = importlib.util.spec_from_file_location(f"controller_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = load_model(mount, tool)            # controller 用名义模型，和 plant 的扰动无关
    return mod.Controller(model, tcp_site or TCP_SITE[tool], params)
