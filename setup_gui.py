"""Install or check the optional Titan desktop. Windows users can run setup/Start.cmd."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.request import urlopen
import venv


ROOT = Path(__file__).resolve().parent
DESKTOP = ROOT / "desktop"
RUNTIME = DESKTOP / ".runtime"
VENV = RUNTIME / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
SETUP = ROOT / "setup"
REQUIREMENTS = SETUP / "requirements-gui.txt"
UV = RUNTIME / "uv.exe"
UV_SHA256 = "6f6a56ca3972fb9cee588969bb47ae8578c8a19e484eb3cb6bea3aeaca8f4646"


def install_packages():
    for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, expected = line.split("==")
        try:
            if version(name) != expected:
                break
        except PackageNotFoundError:
            break
    else:
        return
    print("Installing desktop dependencies in the project environment...", flush=True)
    if os.name == "nt" and UV.is_file():
        if sha256(UV.read_bytes()).hexdigest() != UV_SHA256:
            raise ValueError("Unexpected uv binary. Remove desktop/.runtime/uv.exe and retry.")
        cmd = [UV, "pip", "install", "--python", PYTHON]
    else:
        cmd = [PYTHON, "-I", "-m", "pip", "install", "--disable-pip-version-check"]
    subprocess.run([*cmd, "--only-binary", ":all:", "-r", REQUIREMENTS], check=True)


def download(job):
    url, target, checksum = job
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read()
            if sha256(data).hexdigest() != checksum:
                raise ValueError(f"Checksum mismatch for {url}")
            break
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as temp:
        temp.write(data)
    Path(temp.name).replace(target)


def prepare_sources():
    manifest = json.loads((SETUP / "gui-sources.json").read_bytes())
    for name, source in manifest.items():
        key = name.upper()
        if override := os.environ.get(key):
            path = Path(override).expanduser().resolve()
            if not path.is_dir():
                raise FileNotFoundError(f"Check {key} or unset it for automatic setup: {path}")
            os.environ[key] = str(path)
            print(f"Using {key} override at {path}")
            continue
        path = RUNTIME / name
        base = f"https://raw.githubusercontent.com/{source['owner']}/{name}/{source['commit']}"
        jobs = []
        for file, digest in source["sha256"].items():
            target = path / file
            if not target.is_file() or sha256(target.read_bytes()).hexdigest() != digest:
                jobs.append((f"{base}/{file}", target, digest))
        if jobs:
            print(f"Downloading and verifying {len(jobs)} files from {name} "
                  f"at {source['commit'][:12]}...", flush=True)
            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(download, jobs))
        os.environ[key] = str(path)


def verify():
    """Load the packaged solver, Qt, local practice API and Titan optics offscreen."""
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    sys.path[:0] = [str(DESKTOP), str(ROOT)]
    from titan_app.environment import configure
    configure()
    from main import create_app
    from mlm3.column_oracle.twin import ColumnControl, open_titan
    from mlm3.column_oracle.identifiability import NominalModel
    from tem_twin3 import column_mode
    from emtwin.MicroscopeBuilder import build, load_tree
    from emtwin.RaySim import RaySim
    import numba
    import scipy
    import threadpoolctl
    import solver
    from solver_core import pupil_reference

    drawing = Path(os.environ["EDMORE"]) / "vendor/talos-twin/nexus/titan_3217_tem.yaml"
    build(load_tree(str(drawing)))
    pupil_reference._responses(pupil_reference.TABLE)
    if not all(map(callable, [ColumnControl.acquire, open_titan, NominalModel.set_params,
                              column_mode.configure, RaySim, threadpoolctl.threadpool_limits])):
        raise RuntimeError("Incompatible public Titan API")
    if Path(solver.__file__).resolve() != ROOT / "solver.py":
        raise RuntimeError("Unexpected competition solver")
    app = create_app()
    app.processEvents()
    app.quit()
    print(f"Titan desktop verified with Python {sys.version.split()[0]}, "
          f"Qt {version('PySide6-Essentials')}, SciPy {scipy.__version__}, Numba {numba.__version__}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--launch", action="store_true", help="Start the desktop after setup")
    parser.add_argument("--verify", action="store_true", help="Check the desktop offscreen and exit")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Use Python 3.12 or setup/Start.cmd on Windows.")
    if Path(sys.prefix).resolve() != VENV.resolve():
        if not PYTHON.is_file():
            print(f"Creating local environment in {VENV}", flush=True)
            venv.EnvBuilder(with_pip=True).create(VENV)
        return subprocess.call([PYTHON, "-I", "-u", __file__, *sys.argv[1:]])
    os.environ.setdefault("MPLCONFIGDIR", str(RUNTIME / "matplotlib"))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(RUNTIME / "numba"))
    install_packages()
    prepare_sources()
    if args.launch and not args.verify:
        print("Starting Titan...", flush=True)
        return subprocess.call([PYTHON, "-E", "-s", DESKTOP / "main.py"], cwd=ROOT)
    verify()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"Titan desktop setup failed: {exc}") from exc
