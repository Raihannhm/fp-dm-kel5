"""Muat fungsi bantu dari ``src/sec_*.py`` tanpa menjalankan sel notebook yang berat.

Hanya import tingkat atas, konstanta literal, dan definisi fungsi yang
dieksekusi. Ini cara yang sama dengan ``tests/src_loader.py`` supaya logika
prediksi tetap berasal dari sumber notebook.
"""
import ast
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"


def _is_literal(value):
    try:
        ast.literal_eval(value)
        return True
    except ValueError:
        return False


def _resolve_src(name):
    path = SRC_DIR / name
    if path.exists():
        return path
    alt_name = re.sub(r"^sec_\d+_", "", Path(name).stem) + ".py"
    alt = SRC_DIR / alt_name
    if alt.exists():
        return alt
    raise FileNotFoundError(f"Berkas sumber tidak ditemukan di {SRC_DIR}: {name}")


def load_helpers(*src_files):
    """Namespace berisi semua fungsi dari berkas src yang diberikan (berurutan)."""
    namespace = {"np": np, "pd": pd, "Path": Path}
    for name in src_files:
        tree = ast.parse(_resolve_src(name).read_text(encoding="utf-8"))
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                try:
                    exec(compile(ast.Module([node], []), name, "exec"), namespace)
                except Exception:
                    pass
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) or (isinstance(node, ast.Assign)
                                                     and _is_literal(node.value)):
                exec(compile(ast.Module([node], []), name, "exec"), namespace)
    return SimpleNamespace(**namespace)
