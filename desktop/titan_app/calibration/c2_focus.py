"""Plan paired C2 wobbles at the grating and detector using the fitted public model."""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

from titan_app.calibration.calibration_fit import check_stop
from titan_app.calibration.calibration_plan import AP, C1, C2, COILS, Exposure

GROUP = "c2_refine"
STEER = COILS[-1]


def command(defaults, c1=0., c2=0., shift=0., specimen=False):
    return replace(defaults, lenses=dict.fromkeys(defaults.lenses, 0.) | {C1: c1, C2: c2},
                   deflectors=dict.fromkeys(defaults.deflectors, (0., 0.)) | {STEER: (shift, 0.)},
                   specimen=specimen, ht_volts=0., exposure_ms=10., binning=4)


def spot(model, cmd, params, branch, plane):
    """Return the paraxial edge in the two transverse coordinates, in micrometres."""
    model.apply(cmd, params, branch)
    if not hasattr(model, "_focus_ray"):
        z0 = 0.305
        prefix, _ = model.rs._paraxial_map(model.scope.source.z, z0)
        model._focus_ray = model.Rays(z0, 1.e-9 * prefix[:, 2][None, :], np.zeros(1),
                                      np.ones(1), np.zeros((1, 2)))
    planes = [(model.elements[AP].z, "ap"), (plane, "focus")]
    path = model.rs.trace(model._focus_ray, planes=planes, apertures=False, atol=(1.e-23, 1.e-21))
    a = np.linalg.norm(path.at("ap")[0][0, :2])
    if not np.isfinite(a) or a < 1.e-14:
        raise ValueError("Invalid aperture transfer near a crossover.")
    return path.at("focus")[0][0, :2] * (0.5 * model.nominal[AP]["diameter_um"] / a)


def _crossing(model, defaults, params, branch, c1, specimen, stop):
    plane = model.scope.sample.z if specimen else model.plane[0][0]

    def edge(value):
        check_stop(stop)
        return spot(model, command(defaults, c1, value), params, branch, plane)

    bounds = (0.25, 1.997) if not c1 else (0.8, 1.997)
    fit = minimize_scalar(lambda value: np.linalg.norm(edge(value)) ** 2, method="bounded",
                          bounds=bounds, options={"xatol": 1.e-9})
    u = float(fit.x)
    if not fit.success or fit.fun > 1.e-6:
        return None
    slope = np.linalg.norm(edge(u + .0002) - edge(u - .0002)) / .0004
    if not np.isfinite(slope) or slope < 30.:
        return None
    target = (.222 if c1 else .21) if specimen else (.14 if c1 else .94)
    delta = float(target / slope)
    if not 0. < u - delta < u + delta < 2.:
        return None
    return (u - delta, u + delta), target


def mirrored(packet):
    """Repeat with opposite horizontal steering to test detector symmetry."""
    return [replace(s, commands=replace(s.commands, deflectors={
        name: (-x, -y) for name, (x, y) in s.commands.deflectors.items()
    })) if s.mode == "split" else s for s in packet]


def plan(model, defaults, params, stop=None):
    """Use full matched blocks so the two approaches never share an assumed lens gain."""
    check_stop(stop)
    unit = model.predict(command(defaults, shift=.1), params, 0)[0] / .1
    if not np.isfinite(unit) or abs(unit) < 1.:
        raise ValueError("No reliable horizontal image steering response.")
    groups = []
    for c1 in (0., 1.85, 1.25):
        steps = []
        for b in (1, -1):
            for specimen in (True, False):
                found = _crossing(model, defaults, params, b, c1, specimen, stop)
                if not found:
                    continue
                pair, target = found
                for u in pair:
                    if specimen:
                        ref = command(defaults, c1, u)
                        steps.append(Exposure(GROUP, "open", 1, ref, b))
                        steps.append(Exposure(GROUP, "grating", 1, replace(ref, specimen=True), b))
                    else:
                        cmd = command(defaults, c1, u, float(.60 * target / unit))
                        steps.append(Exposure(GROUP, "split", 1, cmd, b))
        if len(steps) == 12:
            groups.append(steps)
    return groups
