"""Local L3 gun correction using matched high-drive, open-column image pairs."""

from math import hypot

import numpy as np

from titan_app.calibration.calibration_optics import Optics
from titan_app.calibration.calibration_plan import AP, GUN


_FIELDS = ("z_mm", "gain_mT_per_unit", "rotation_deg")
# Tiny steps make the gun-position derivative sensitive to integration error.
# These central differences are small compared with the physical prior widths.
_STEPS = np.array([0.08, 4e-5, 0.03])


def _check_stop(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("Gun refinement stopped.")


def _samples(rows):
    for row in rows:
        cmd = row.cmd
        if row.group == "holdout" or row.branch or cmd.specimen or cmd.ht_volts or any(cmd.lenses.values()):
            continue
        if any(any(v) for name, v in cmd.deflectors.items() if name != GUN):
            continue
        drive = hypot(*cmd.deflectors.get(GUN, (0.0, 0.0)))
        if 0.65 <= drive <= 4.5 and np.isfinite(row.y).all() and row.y[2] > 0.0:
            yield drive, row


def refine_gun(nominal, rows, params, stop=None, *, precise=False):
    """Take one guarded Gauss–Newton step from the current physical estimate.

    Each reduced observation already combines opposite steering polarities.
    Keep the aperture height fixed. Re-evaluate the candidate in the nonlinear
    model and retain the input estimate if the image residual fails to fall.
    """
    _check_stop(stop)
    selected = list(_samples(rows))
    drives = {round(v, 6) for v, _ in selected}
    info = dict(accepted=False, pairs=len(selected), unique_drives=len(drives))

    def reject(message):
        return params, dict(info, reason=message)

    if len(drives) < 4 or max(drives) < 2.0 or max(drives) - min(drives) < 1.0:
        return reject("Insufficient range of matched gun drives.")
    x = np.array([params[GUN][k] for k in _FIELDS], dtype=float)
    if not np.isfinite(x).all() or x[1] <= 0 or not np.isfinite(params[AP]["z_mm"]):
        return reject("Invalid starting gun or aperture estimate.")
    model = Optics(nominal)
    model.rs.rtol = 1.e-12 if precise else 1.e-10
    if precise:
        info["rtol"] = model.rs.rtol
    from mlm3.column_oracle.score import prior_sigma

    centre = np.array([nominal[GUN][k] for k in _FIELDS])
    limit = 2.5 * np.array([prior_sigma(k, nominal[GUN]) for k in _FIELDS])
    if precise:
        x = np.clip(x, centre - limit, centre + limit)

    def unpack(v):
        return params | {GUN: params[GUN] | dict(zip(_FIELDS, map(float, v), strict=True))}

    def predict(v):
        state = unpack(v)
        values = []
        for _, row in selected:
            _check_stop(stop)
            y = model.predict(row.cmd, state, 0) + model.energy_correction(row.cmd, state, 0)
            if not np.isfinite(y).all() or y[2] <= 0:
                raise ValueError("Invalid gun response.")
            values.append(y)
        return np.array(values)

    try:
        predicted = predict(x)
        observed = np.array([row.y for _, row in selected])
        # At a similar number of detected electrons, centroid error scales
        # with pupil radius. Cap the influence of very small pupils.
        width = np.maximum(125.0, predicted[:, 2:]) / 150.0
        residual = ((observed - predicted) / width).ravel()
        info["before_norm"] = float(np.linalg.norm(residual))
        if info["before_norm"] < 1e-8:
            return reject("Image residual already negligible.")
        def derivative(h):
            if not precise:
                return ((predict(x + h) - predict(x - h)) / (2.0 * width)).ravel()
            plus = np.minimum(x+h, centre+limit)
            minus = np.maximum(x-h, centre-limit)
            j = np.argmax(h)
            # The solve below expects derivatives per nominal step.
            return ((predict(plus)-predict(minus)) * (h[j]/(plus[j]-minus[j])) / width).ravel()
        jac = np.column_stack([derivative(h) for h in np.diag(_STEPS)])
        change, _, rank, singular = np.linalg.lstsq(jac, residual, rcond=1e-8)
        if rank != len(x) or singular[0] > 500.0 * singular[-1]:
            return reject("Indistinguishable gun responses.")
        info["condition"] = float(singular[0] / singular[-1])
        trial = np.clip(x + change * _STEPS, centre - limit, centre + limit)
        if (not np.isfinite(trial).all() or trial[1] <= 0
                or np.any(np.abs(trial - x) > [0.5, 0.001, 0.3])):
            return reject("Correction outside the local model range.")
        info["after_norm"] = float(np.linalg.norm((observed - predict(trial)) / width))
        if info["after_norm"] >= info["before_norm"] * 0.999:
            return reject("No meaningful improvement in measured gun responses.")
    except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
        return reject(str(exc))

    info.update(accepted=True, reason="Improved open-column responses.", delta_z_mm=float(trial[0] - x[0]))
    return unpack(trial), info
