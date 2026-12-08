"""MemDerive harness: download-at-runtime adapter, offline mock, five retrieval arms."""

from __future__ import annotations

import sys
from pathlib import Path

__all__ = ["__version__"]

__version__ = "0.1.0"

_PACKAGE_DIR = Path(__file__).resolve().parent
_BENCHMARKS_ROOT = _PACKAGE_DIR.parent
_REPO_ROOT = _BENCHMARKS_ROOT.parent
for _path in (_REPO_ROOT, _BENCHMARKS_ROOT):
    _text = str(_path)
    if _text not in sys.path:
        sys.path.insert(0, _text)
