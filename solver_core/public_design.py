"""Public Titan drawing, ray tracer and scoring scales from the L3 challenge."""

import os
from pathlib import Path
import sys

from environment import HERE


TITAN_DRAWING = Path("vendor/talos-twin/nexus/titan_3217_tem.yaml")


def prior_sigma(key, nominal):
    """Published one-sigma scoring units, independent of the fitted priors."""
    return {
        "z_mm": 2.0,
        "half_width_mm": 0.15 * nominal.get("half_width_mm", 1.0),
        "gain": 0.05,
        "hysteresis": 0.002,
        "gain_mT_per_unit": 0.10 * nominal.get("gain_mT_per_unit", 0.1),
        "rotation_deg": 5.0,
    }[key]


def configure_emtwin():
    """Expose the public ray tracer and return the root containing its drawing."""
    here = HERE
    override = os.environ.get("EDMORE")
    roots = ([Path(override).expanduser().resolve()] if override else
             [here / "third_party" / "EDMORE", here.parent / "EDMORE", here.parent / "edmore"])
    for root in roots:
        library = root / "vendor" / "emtwin"
        if (library / "emtwin/RaySim.py").is_file() and (root / TITAN_DRAWING).is_file():
            if str(library) not in sys.path:
                sys.path.insert(0, str(library))
            return root
    # The L3 evaluator preinstalls the challenge and its public optical model.
    # No simulator or copy of EDMORE is distributed with the solver.
    try:
        from mlm3 import edmore
        root = Path(edmore.root())
    except ImportError:
        import emtwin
        root = Path(emtwin.__file__).resolve().parents[3]
    library = root / "vendor" / "emtwin"
    if not (root / TITAN_DRAWING).is_file() or not (library / "emtwin/RaySim.py").is_file():
        raise ImportError("Missing public Titan drawing or emtwin. Set EDMORE to its checkout.")
    if str(library) not in sys.path:
        sys.path.insert(0, str(library))
    return root
