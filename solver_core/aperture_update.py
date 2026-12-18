"""Independent L3 open-pupil measurement and correlated condenser update."""
from copy import deepcopy

import numpy as np

from .calibration_current import _AXES, _pack
from .calibration_plan import AP, Exposure
from .column_types import Commands
from .public_design import prior_sigma

N_OPEN = 128


def open_steps(defaults):
    cmd = Commands(dict.fromkeys(defaults.lenses, 0.), dict.fromkeys(defaults.deflectors, (0., 0.)),
                   False, 0., 24., 1)
    return [Exposure("open_pupil", "sample_out", 1, cmd, 0)] * N_OPEN


AP_AXIS = _AXES.index((AP, "z_mm"))
NAMES = [".".join(x) for x in _AXES]


def vector(p):
    return np.array([p[n][k] for n, k in _AXES], dtype=float)


def condition(nominal, base, diag, reference):
    """One scalar Kalman update in native units. Invalid measurements are no-ops."""
    try:
        if not reference["usable"]:
            raise ValueError(reference.get("reason", "Unavailable aperture measurement"))
        if diag["columns"] != NAMES:
            raise ValueError("Unrecognized covariance axes")
        prior = np.array([prior_sigma(k, nominal[n]) for n, k in _AXES])
        norm = np.asarray(diag["covariance_prior_units"], dtype=float)
        if norm.shape != (9, 9) or not np.isfinite(norm).all() or not np.allclose(
            norm, norm.T, rtol=1e-5, atol=1e-10
        ):
            raise ValueError("Invalid Compact covariance")
        cov = np.outer(prior, prior) * (norm + norm.T) / 2
        np.linalg.cholesky(cov)
        original = vector(base)
        delta = float(reference["z_mm"]) - original[AP_AXIS]
        noise = float(reference["se_um"]) / 1000
        variance = cov[AP_AXIS, AP_AXIS] + noise**2
        if not (np.isfinite(delta) and 0 < noise <= 0.035 and abs(delta) <= min(0.3, 5*np.sqrt(variance))):
            raise ValueError("Aperture innovation outside local range")
        gain = cov[:, AP_AXIS] / variance
        updated = original + gain * delta
        # Joseph form avoids loss of positive definiteness for precise anchors.
        t = np.eye(9)
        t[:, AP_AXIS] -= gain
        post = t @ cov @ t.T + np.outer(gain, gain) * noise**2
        np.linalg.cholesky(post)
        if (not np.isfinite(updated).all() or not 0 < updated[0] < updated[3] < updated[6]
                or min(updated[[1, 2, 4, 5]]) <= 0. or min(updated[7:]) < 0.
                or max(updated[7:]) > .005):
            raise ValueError("Nonphysical conditioned candidate")
        return _pack(updated.tolist()), dict(
            accepted=True, innovation_um=1000*delta, noise_um=1000*noise,
            prior_sigma_um=1000*np.sqrt(cov[AP_AXIS, AP_AXIS]),
            conditional_sigma_um=1000*np.sqrt(post[AP_AXIS, AP_AXIS]),
            gains_native_per_mm=gain.tolist(), covariance=post.tolist())
    except (ValueError, KeyError, TypeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return deepcopy(base), dict(accepted=False, fallback=str(exc))


def crop32(a, origin, shape):
    if not np.array_equal(shape, [4096, 4096]):
        raise ValueError("Expected 4K open exposure")
    y, x = origin - 2032
    if y < 1 or x < 1 or y + a.shape[0] >= 32 or x + a.shape[1] >= 32:
        raise ValueError("Pupil boundary clipped")
    crop = np.zeros((32, 32), dtype=np.uint32)
    crop[y:y+a.shape[0], x:x+a.shape[1]] = a
    return crop


def apply(nominal, base, sd, diagnostics, reference):
    """Use the independent measurement once per raw fit, including replay."""
    params, update = condition(nominal, base, diagnostics, reference)
    info = dict(diagnostics, aperture_reference=reference, aperture_update=update)
    if not update["accepted"]:
        return base, sd, info
    post = np.asarray(update["covariance"])
    scale = np.array([prior_sigma(k, nominal[n]) for n, k in _AXES])
    info["covariance_prior_units"] = (post / np.outer(scale, scale)).tolist()
    info["source"] += " and independent open pupil"
    return params, _pack(np.sqrt(np.diag(post))), info
