"""Image-only Au {200} diffraction anchors for L3 axial metrology."""

from dataclasses import replace

import numpy as np

from titan_app.calibration.calibration_measure import Sample
from titan_app.calibration.calibration_plan import AP, DL, IL, OL, P1, P2, Plan

D200_M = 0.2039e-9
SETTINGS = ((OL, 0.026), (OL, 0.052), (DL, 0.15), (DL, 0.50), (IL, 0.44), (P1, 0.41), (P2, 0.64))


def diffraction_steps(defaults):
    """Isolate one lens at a time and approach it from both directions."""
    p = Plan(defaults)
    for name, excitation in SETTINGS:
        for direction in (1, -1):
            p.add("diffraction", name, {name: excitation}, specimen=True, single=True, branch=direction)
    return [replace(s, commands=replace(s.commands, exposure_ms=1.0, binning=1)) for s in p.steps]


def _features(z):
    """Preserve radius and tangential displacement modulo fourfold symmetry."""
    r = np.abs(z)
    q = r * np.exp(4j * np.angle(z)) / 4
    return np.array([q.real, q.imag, r])


def _centres(image, origin, shape, pitch):
    row, col = np.nonzero(image)
    if not row.size:
        return None
    weights = image[row, col].astype(float)
    row, col = row + origin[0], col + origin[1]
    if min(np.min(row), np.min(col)) <= 0 or row.max() >= shape[0] - 1 or col.max() >= shape[1] - 1:
        return None
    xy = pitch * ((col + 0.5 - shape[1] / 2) + 1j * (shape[0] / 2 - row - 0.5))
    norm = abs(xy)
    order = np.argsort(norm)
    cumulative = np.cumsum(weights[order])
    # Find a clean radial gap between the 75% direct and 25% scattered dose.
    gap = np.diff(norm[order])
    valid = (cumulative[:-1] > 0.68 * cumulative[-1]) & (cumulative[:-1] < 0.82 * cumulative[-1])
    if not valid.any() or gap[valid].max() < 4 * pitch:
        return None
    j = np.flatnonzero(valid)[np.argmax(gap[valid])]
    ids = order[j + 1 :]
    z, w = xy[ids], weights[ids]
    phi = np.angle(np.average((z / abs(z)) ** 4, weights=w)) / 4
    sectors = np.rint((np.angle(z) - phi) / (np.pi / 2)).astype(int) % 4
    centres, variances = [], []
    for s in range(4):
        selected = sectors == s
        u, v = z[selected], w[selected]
        if not 0.16 * w.sum() < v.sum() < 0.34 * w.sum():
            return None
        c = np.average(u, weights=v)
        if np.max(abs(u - c)) > 0.5 * abs(c):
            return None
        centres.append(c * (-1j) ** s)
        variances.append(np.average(abs(u - c) ** 2, weights=v) / 2)
    return np.array(centres), np.mean(variances), w


def _lens(cmd):
    active = [n for n, value in cmd.lenses.items() if value]
    if (
        not cmd.specimen
        or cmd.ht_volts
        or any(any(q) for q in cmd.deflectors.values())
        or len(active) != 1
        or active[0] not in (OL, DL, IL, P1, P2)
    ):
        raise ValueError("Expected a centred, single-lens Au exposure at nominal HT.")
    return active[0]


def diffraction_measure(cmd, branch, cropped_image, origin, shape):
    """Recover a fourfold satellite response using only camera pixels and binning."""
    name = _lens(cmd)
    pitch = 14.0 * cmd.binning
    data = _centres(cropped_image, origin, shape, pitch)
    if data is None:
        return None
    centres, var, packets = data
    center = centres.mean()
    # The ideal effective radius is unchanged by a 90 degree rotation.
    # Use the scatter between equivalent sectors to account for sparse beams.
    scatter = np.sqrt(np.mean(abs(centres - center) ** 2) / 6)
    noise = np.sqrt(var * (1 / packets.sum() + 1 / 100_000))
    # A spot smaller than a few detector pixels can be strongly quantized,
    # even if all four symmetrically related sectors give the same centroid.
    quantization = pitch / np.sqrt(12) if var < pitch**2 else 0.0
    sd = np.hypot(max(noise, scatter, quantization), 0.35)
    return Sample("diffraction", name, cmd, branch, _features(center), np.full(3, sd), np.zeros(2), 0.0)


def diffraction_predict(model, cmd, params, branch):
    """Propagate the +x Bragg order on the independent column at nominal HT."""
    _lens(cmd)
    from emtwin.RaySim import wavelength

    model.apply(cmd, params, branch)
    s = model.scope.sample.z
    bundle = model._pupil(model.elements[AP].z)
    xy, alive = model.rs.trace(bundle, planes=[(s, "specimen")], apertures=False).at("specimen")
    if not alive.all():
        raise ValueError("Non-finite ray at the specimen.")
    xy = xy.copy()
    xy[:, 2] += wavelength(model.scope.source.beam_energy) / D200_M
    rays = model.Rays(s, xy, np.zeros(5), np.ones(5), np.zeros((5, 2)))
    end, alive = model.rs.trace(rays, planes=model.plane, apertures=False).at("camera")
    if not np.all(alive) or not np.isfinite(end).all():
        raise ValueError("Non-finite diffraction ray.")
    mean = 0.25 * end[0, :2] + 0.75 * end[1:, :2].mean(axis=0)
    return _features(complex(*mean) * 1e6)
