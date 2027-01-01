"""TIDE v8.1 two-pass PCK. Reuses the existing v7 environment and splits, read-only."""
import os
import sys
from pathlib import Path

os.environ.setdefault("STAGEENV_DATA", "v3")

PKG_DIR = Path(__file__).resolve().parent
V81_ROOT = PKG_DIR.parent
TIDE_ROOT = Path(os.environ.get("TIDE_ROOT", V81_ROOT.parent)).expanduser().resolve()
V7_ROOT = TIDE_ROOT / "v7"
STAGEEVO_ROOT = TIDE_ROOT.parent

for p in (
    str(V7_ROOT),
    str(TIDE_ROOT),
    str(STAGEEVO_ROOT / "environment"),
    str(STAGEEVO_ROOT / "scripts"),
    str(STAGEEVO_ROOT / "baselines" / ".pydeps"),
):
    if p not in sys.path:
        sys.path.insert(0, p)

if str(V81_ROOT) in sys.path:
    sys.path.remove(str(V81_ROOT))
sys.path.insert(0, str(V81_ROOT))

DATA_V75 = V7_ROOT / "data" / "v75"
RUNS_V81 = V81_ROOT / "runs"
RUNS_V8 = RUNS_V81  # backward-compatible alias inside package
