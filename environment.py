"""Find the bundled Titan sources and keep machine-specific state out of sync."""

import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
_API_FILE = Path("mlm3/column_oracle/twin.py")
NESTED = (HERE.parent / _API_FILE).is_file()
WORKSPACE = HERE.parent.parent if NESTED else HERE.parent
BUNDLED = HERE / "third_party"
if os.name == "nt":
    _default = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local")) / "Hackathon3"
else:
    _default = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "Hackathon3"
LOCAL = Path(os.environ.get("HACKATHON3_HOME") or _default).expanduser().resolve()
RUNS = LOCAL / "runs"
PYTHON = LOCAL / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def challenge_checkout():
    override = os.environ.get("MLM3_CHALLENGES")
    if override:
        return Path(override).expanduser().resolve()
    if (BUNDLED / "MLM3_Challenges" / _API_FILE).is_file():
        return BUNDLED / "MLM3_Challenges"
    return HERE.parent if NESTED else WORKSPACE / "MLM3_Challenges"


# Keep REPO as the path to the official API for existing project scripts.
REPO = challenge_checkout()


def configure():
    if not (REPO / _API_FILE).is_file():
        raise ImportError(
            f"Missing {REPO / _API_FILE}. Sync third_party or set MLM3_CHALLENGES. "
            "See PORTABILITY.md."
        )
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    override = os.environ.get("EDMORE")
    roots = ([Path(override).expanduser().resolve()] if override else
             [root / name for root in (REPO.parent, BUNDLED, WORKSPACE)
              for name in ("EDMORE", "edmore")])
    for root in roots:
        if ((root / "vendor/emtwin/edmore_emtwin.py").is_file()
                and (root / "vendor/talos-twin/tem_twin3/column_mode.py").is_file()):
            os.environ["EDMORE"] = str(root)
            break
    else:
        raise ImportError("TEM Twin or emtwin missing. Sync third_party/EDMORE or check EDMORE.")
    os.environ.setdefault("NUMBA_CACHE_DIR", str(LOCAL / "numba"))
    os.environ.setdefault("NUMBA_NUM_THREADS", str(min(8, os.cpu_count() or 1)))
