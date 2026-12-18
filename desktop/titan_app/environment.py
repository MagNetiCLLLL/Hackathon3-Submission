"""Resolve the public solver and the desktop's local simulator dependencies."""

import os
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parent
HERE = PACKAGE.parent
PROJECT_ROOT = HERE.parent
RUNTIME = HERE / ".runtime"
ASSETS = PACKAGE / "assets"
_API_FILE = Path("mlm3/column_oracle/twin.py")


def challenge_checkout():
    return Path(os.environ.get("MLM3_CHALLENGES") or RUNTIME / "MLM3_Challenges").expanduser().resolve()


def edmore_checkout():
    return Path(os.environ.get("EDMORE") or RUNTIME / "EDMORE").expanduser().resolve()


REPO = challenge_checkout()


def configure(*, limit_resources=True):
    if not (REPO / _API_FILE).is_file():
        raise ImportError(
            f"Missing {REPO / _API_FILE}. Run desktop setup or set MLM3_CHALLENGES to the official checkout."
        )
    path = edmore_checkout()
    if not (path / "vendor/emtwin/edmore_emtwin.py").is_file():
        raise ImportError(f"Missing EDMORE in {path}. Run desktop setup or set EDMORE to its checkout.")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    os.environ["EDMORE"] = str(path)
    os.environ.setdefault("NUMBA_CACHE_DIR", str(RUNTIME / "numba"))
    if limit_resources:
        from titan_app.resources import configure_resources
        configure_resources()
