#!/usr/bin/env python3
"""Step 1: 检查（并可选修复）URDF / MJCF 里的 mesh 路径。

只用 Python 标准库，可以直接在朋友电脑上跑（不需要装 mujoco）。

用法:
    python3 check_mesh_paths.py <模型文件夹>          # 只检查
    python3 check_mesh_paths.py <模型文件夹> --fix    # 把能找到的文件改成相对路径（会先备份成 .bak）

它会:
  * 扫描文件夹里所有 .urdf / .xacro / .xml
  * 列出每个 filename= / file= 引用，标记出
      - 绝对路径 (/home/xxx/..., C:\\...)
      - package:// 路径
      - 找不到的文件
  * MJCF 会考虑 <compiler meshdir=... texturedir=... assetdir=...>
  * --fix: 在文件夹里按文件名查找同名文件，把引用改写成相对路径
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

MESH_EXTS = {".stl", ".obj", ".dae", ".msh", ".ply", ".png", ".skn"}
ATTR_RE = re.compile(r'(\b(?:filename|file)\s*=\s*")([^"]*)(")')


def is_bad(ref: str) -> str | None:
    if ref.startswith("package://"):
        return "package://"
    if ref.startswith("file://"):
        return "file://"
    if os.path.isabs(ref) or re.match(r"^[A-Za-z]:[\\/]", ref):
        return "absolute"
    return None


def mjcf_dirs(path: Path) -> dict[str, str]:
    """读 MJCF 的 <compiler meshdir/texturedir/assetdir>。"""
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        return {}
    comp = root.find("compiler")
    if comp is None:
        return {}
    return {k: comp.get(k) for k in ("meshdir", "texturedir", "assetdir") if comp.get(k)}


def resolve(ref: str, xml_file: Path, tag: str, dirs: dict[str, str], is_urdf: bool) -> Path:
    base = xml_file.parent
    if not is_urdf and tag != "include":
        sub = None
        if tag in ("mesh", "skin", "hfield"):
            sub = dirs.get("meshdir") or dirs.get("assetdir")
        elif tag == "texture":
            sub = dirs.get("texturedir") or dirs.get("assetdir")
        if sub:
            base = base / sub
    return (base / ref).resolve()


def build_index(folder: Path) -> dict[str, list[Path]]:
    index: dict[str, list[Path]] = {}
    for p in folder.rglob("*"):
        if p.is_file() and (p.suffix.lower() in MESH_EXTS or p.suffix.lower() == ".xml"):
            index.setdefault(p.name, []).append(p)
    return index


def scan_file(xml_file: Path, folder: Path, index, fix: bool) -> int:
    is_urdf = xml_file.suffix.lower() in (".urdf", ".xacro")
    dirs = {} if is_urdf else mjcf_dirs(xml_file)
    text = xml_file.read_text(encoding="utf-8", errors="replace")
    n_problems = 0
    replacements: list[tuple[str, str]] = []

    print(f"\n=== {xml_file.relative_to(folder)}  ({'URDF' if is_urdf else 'MJCF'})")
    if dirs:
        print(f"    compiler: {dirs}")

    for lineno, line in enumerate(text.splitlines(), 1):
        for m in ATTR_RE.finditer(line):
            ref = m.group(2)
            tag_m = re.search(r"<\s*(\w+)[^<]*$", line[: m.start()])
            tag = tag_m.group(1) if tag_m else "?"
            bad = is_bad(ref)
            target = None if bad else resolve(ref, xml_file, tag, dirs, is_urdf)
            exists = target is not None and target.exists()

            status = "OK"
            if bad:
                status = f"BAD ({bad})"
            elif not exists:
                status = "MISSING"
            if status != "OK":
                n_problems += 1
            print(f"  L{lineno:<5} <{tag}> {status:<18} {ref}")

            if fix and status != "OK":
                name = Path(ref.replace("\\", "/")).name
                cands = index.get(name, [])
                if len(cands) == 1:
                    # 计算新的相对路径（相对于 xml 所在目录 或 meshdir）
                    base = xml_file.parent
                    if not is_urdf and tag in ("mesh", "skin", "hfield", "texture"):
                        sub = dirs.get("meshdir" if tag != "texture" else "texturedir") or dirs.get("assetdir")
                        if sub:
                            base = (base / sub).resolve()
                    new_ref = os.path.relpath(cands[0].resolve(), base.resolve()).replace(os.sep, "/")
                    replacements.append((m.group(0), m.group(1) + new_ref + m.group(3)))
                    print(f"          -> fix: {new_ref}")
                elif len(cands) > 1:
                    print(f"          -> 有 {len(cands)} 个同名文件，需要手动改: {[str(c.relative_to(folder)) for c in cands]}")
                else:
                    print(f"          -> 文件夹里找不到 {name}，需要从朋友电脑上找到它并复制进来")

    if fix and replacements:
        shutil.copy2(xml_file, xml_file.with_suffix(xml_file.suffix + ".bak"))
        for old, new in replacements:
            text = text.replace(old, new, 1)
        xml_file.write_text(text, encoding="utf-8")
        print(f"  [已改写 {len(replacements)} 处，备份为 {xml_file.name}.bak]")
    return n_problems


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--fix", action="store_true", help="把能定位到的文件改写为相对路径")
    args = ap.parse_args()

    folder = args.folder.resolve()
    files = sorted(
        p for p in folder.rglob("*")
        if p.suffix.lower() in (".urdf", ".xacro", ".xml") and not p.name.endswith(".bak")
    )
    if not files:
        print(f"{folder} 里没有 .urdf/.xacro/.xml 文件")
        return 1
    index = build_index(folder)

    total = sum(scan_file(f, folder, index, args.fix) for f in files)

    big = [p for p in folder.rglob("*") if p.is_file() and p.stat().st_size > 50 * 1024 * 1024]
    print("\n=== 汇总")
    print(f"  扫描 {len(files)} 个文件，问题 {total} 处" + ("（--fix 后请再跑一次确认）" if args.fix and total else ""))
    for p in big:
        mb = p.stat().st_size / 1024 / 1024
        print(f"  大文件 {mb:.0f} MB: {p.relative_to(folder)}  "
              + ("-> 超过 GitHub 100MB 上限，需要 Git LFS 或简化 mesh" if mb > 100 else "-> 建议简化或用 Git LFS"))
    if any(f.suffix.lower() == ".xacro" for f in files):
        print("  发现 .xacro：MuJoCo 不能直接读，先在 ROS 环境里 `xacro x.urdf.xacro > x.urdf` 展开")
    return 0 if total == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
