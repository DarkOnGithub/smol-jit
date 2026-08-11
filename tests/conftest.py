from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_IMPORT_PATHS = (str(_ROOT / "src"), str(_ROOT))
if existing_path := os.environ.get("PYTHONPATH"):
    _IMPORT_PATHS += (existing_path,)
os.environ["PYTHONPATH"] = os.pathsep.join(_IMPORT_PATHS)
