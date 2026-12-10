"""
按名字或文件路径加载 controller。每个 controller 文件里定义一个 `class Controller(IKController)`。

    make_controller("dls", mount="0", tool="none")
    make_controller("controllers/qp.py", ...)
    make_controller("path/to/my_new_controller.py", ..., params={"w_wrist": 0.5})
"""
import importlib.util
import json
from pathlib import Path

from robot_model import TCP_SITE, load_model

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RESULTS = ROOT / "results"
BUILTIN = {"dls": "dls.py", "qp": "qp.py", "mink": "mink_ik.py", "osc": "osc.py",
           "qp_cpp": "qp_cpp.py", "dls_cpp": "dls_cpp.py"}      # *_cpp：C++ 核心（先编译 cpp/，见 README）


def available() -> list[str]:
    """内置的名字 + controllers/ 里其他 .py 文件（自己写的 controller 放进这个文件夹就会出现在网页的列表里）。"""
    extra = sorted(f"controllers/{p.name}" for p in HERE.glob("*.py")
                   if not p.name.startswith("_") and p.name not in ("__init__.py", "base.py")
                   and p.name not in BUILTIN.values())
    return list(BUILTIN) + extra


def controller_file(name: str) -> str:
    """网页上显示用：这个 controller 对应哪个文件（相对仓库根目录）。"""
    return f"controllers/{BUILTIN[name]}" if name in BUILTIN else name


def check_name(name: str) -> str:
    """只允许 available() 里的（网页 / 实时控制通道传来的名字都要过这一关）。"""
    if name in available():
        return name
    raise ValueError(f"未知 controller：{name}（内置的，或 controllers/ 里的 .py 文件）")


def check_params_path(path: str | None) -> str | None:
    """参数文件必须是 results/ 里已经存在的 .json。"""
    if not path:
        return None
    p = (ROOT / path).resolve()
    if RESULTS.resolve() not in p.parents or p.suffix != ".json" or not p.exists():
        raise ValueError(f"参数文件必须是 results/ 里存在的 .json：{path}")
    return str(p.relative_to(ROOT))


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


def make_controller(name_or_path: str, mount: str = "0", tool: str = "none", params: dict | None = None,
                    tcp_site: str | None = None):
    path = controller_path(name_or_path)
    spec = importlib.util.spec_from_file_location(f"controller_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    model = load_model(mount, tool)            # controller 用名义模型，和 plant 的扰动无关
    return mod.Controller(model, tcp_site or TCP_SITE[tool], params)
