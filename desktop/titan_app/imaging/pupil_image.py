"""Pixel-only measurements of the centre and RMS-equivalent open-beam radius.

The pupil is locally well approximated by a projected uniform disc. A two-
dimensional edge fit uses the area of its intersection with each boundary
pixel. If the image disagrees with this model, fall back to its integrated
moments. No dose readback, simulator state or practice labels enter the fit.
"""

import numpy as np

from titan_app.solvers.l1_measure import marginal


def _boundary(v):
    """Return (row, col, covered area, area derivative) for each edge pixel.

    The boundary is x = cx + a cos(t), y = cy + h cos(t) + b sin(t).
    Split it at horizontal and vertical grid crossings. On each arc,
    Green's theorem gives the area integral of (x - col) dy. The right
    pixel edge supplies the remaining vertical segment. The shape
    derivative of an arc is the integral of dX dy - dY dx.
    """
    cx, cy, a, h, b = v
    r = np.hypot(h, b)
    x = np.arange(np.floor(cx - a) + 1.0, np.ceil(cx + a))
    y = np.arange(np.floor(cy - r) + 1.0, np.ceil(cy + r))
    tx = np.arccos(np.clip((x - cx) / a, -1.0, 1.0))
    ty = np.arccos(np.clip((y - cy) / r, -1.0, 1.0))
    phi = np.arctan2(b, h)
    knots = np.sort(np.concatenate([tx, -tx, phi + ty, phi - ty, [0.0]]) % (2 * np.pi))
    knots = np.r_[knots, 2 * np.pi]
    lo, hi = knots[:-1], knots[1:]
    mid, span = (lo + hi) / 2, hi - lo
    co, si = np.cos(mid), np.sin(mid)
    col, row = np.floor(cx + a * co).astype(int), np.floor(cy + h * co + b * si).astype(int)
    # Integrals of cos, sin, cos^2, cos*sin and sin^2 on each arc.
    half = 2 * np.sin(span / 2)
    c, s = co * half, si * half
    cc = (span + np.cos(2 * mid) * np.sin(span)) / 2
    cs, ss = co * si * np.sin(span), span - cc
    dy = b * c - h * s
    jac = np.stack([dy, a * s, b * cc - h * cs, a * cs, a * ss], axis=1)
    arc = (cx - col) * dy + a * jac[:, 2]
    # A near-tangent arc can revisit a pixel. Add that pixel's right
    # segment only once, after accumulating all its boundary arcs.
    stride = int(np.ptp(col)) + 1
    _, ids, inverse = np.unique(row * stride + col, return_index=True, return_inverse=True)
    row, col = row[ids], col[ids]
    area = np.bincount(inverse, weights=arc)
    derivatives = np.stack([np.bincount(inverse, weights=j) for j in jac.T], axis=1)
    t = (col + 1.0 - cx) / a
    step = b * np.sqrt(np.maximum(0.0, 1.0 - t * t))
    y0 = cy + h * t - row
    area += np.clip(y0 + step, 0.0, 1.0) - np.clip(y0 - step, 0.0, 1.0)
    return row, col, np.clip(area, 0.0, 1.0), derivatives


def _moments(image):
    """Correct the leading quantization error of projected ellipse moments."""
    n = image.sum()
    x, y = np.arange(image.shape[1]) + 0.5, np.arange(image.shape[0]) + 0.5
    cols, rows = image.sum(0), image.sum(1)
    cx, sx = marginal(cols)
    cy, sy = marginal(rows)
    raw_cx, raw_cy = cols @ x / n, rows @ y / n

    def projection(c, sd, grid):
        # Estimate the unbinned projected radius. A simple 1/12 subtraction
        # leaves discontinuous phase-dependent errors near integer diameters.
        r = 2 * np.sqrt(max(0.05, sd * sd - 1 / 12))
        bounds = np.arange(-1.0, len(grid) + 2.0)
        for _ in range(4):
            u = np.clip((bounds - c) / r, -1.0, 1.0)
            p = np.diff((np.arcsin(u) + u * np.sqrt(1 - u * u)) / np.pi)
            delta = bounds[:-1] + 0.5 - c
            var = p @ (delta * delta) - (p @ delta) ** 2
            r = np.sqrt(max(0.2, r * r + 4 * (sd * sd - var)))
        return r

    a, d = projection(cx, sx, x), projection(cy, sy, y)
    # The projected ellipse correction can diverge on a ring or double
    # spot. An integrated pixel centre cannot be wrong by over half a bin.
    if abs(cx - raw_cx) > 0.5 or abs(cy - raw_cy) > 0.5 or a > len(x) / 2 + 0.5 or d > len(y) / 2 + 0.5:
        cx, cy = raw_cx, raw_cy
        a, d = 2 * np.sqrt(np.maximum(0.05, np.array([sx, sy]) ** 2 - 1 / 12))
    h = 4 * ((y - cy) @ image @ (x - cx)) / n / a
    h = np.clip(h, -d, d)
    b = np.sqrt(max(0.0001, d * d - h * h))
    return np.array([cx, cy, a, h, b])


def _density_area(v, initial, row, col, area):
    """Integrate a weak pupil gradient over the cut pixels.

    In ellipse coordinates (u, w) the measured profile has leading terms
    1 + beta*(1/2 - u**2 - w**2) + gx*u + gy*w. The integrated moments
    supply the coefficients without differentiating noisy pixel counts.
    The corresponding flux vanishes on the ellipse rim, leaving just four
    straight pixel edges in the divergence integral.
    """
    x, y, a, h, b = v
    transform = np.array([[a, 0.0], [h, b]])
    mu = np.linalg.solve(transform, initial[:2] - v[:2])
    scale = np.linalg.solve(transform, [[initial[2], 0.0], [initial[3], initial[4]]])
    beta = np.clip(12 * (0.5 - 0.25 * np.sum(scale**2) - mu @ mu), -0.2, 0.2)
    gx, gy = np.clip(4 * mu, -0.3, 0.3)

    def integral(start, half, axis_squared):
        # Integral of (1-u^2-w^2) over a straight portion of a pixel edge.
        lo = np.clip(start, -half, half)
        hi = np.clip(start + 1.0, -half, half)
        return (hi - lo) * (half**2 - (hi**2 + hi * lo + lo**2) / 3.0) / axis_squared

    def vertical(dx):
        u = dx / a
        half = b * np.sqrt(np.maximum(0.0, 1.0 - u * u))
        return (0.25 * beta * dx - 0.5 * a * gx) * integral(row - y - h * u, half, b * b)

    def horizontal(dy):
        q = h * h + b * b
        size = (a * b) ** 2 / q
        half = np.sqrt(np.maximum(0.0, size * (1.0 - dy**2 / q)))
        return (0.25 * beta * dy - 0.5 * (h * gx + b * gy)) * integral(col - x - a * h * dy / q, half, size)

    return np.maximum(
        0.0,
        area + vertical(col + 1.0 - x) - vertical(col - x) + horizontal(row + 1.0 - y) - horizontal(row - y),
    )


def _fit(image, v, samples):
    """Fit edge counts by variance-weighted Gauss-Newton updates."""
    n = image.sum()
    initial = v
    height, width = image.shape
    for _ in range(9):
        row, col, area, jac = _boundary(v)
        inside = (row >= 0) & (row < height) & (col >= 0) & (col < width)
        a, b = v[2], v[4]
        density = samples / (np.pi * a * b)
        if min(a, b) >= 2.8 and samples > 50000:
            area = _density_area(v, initial, row, col, area)
        measured = np.zeros_like(area)
        measured[inside] = image[row[inside], col[inside]] * (samples / n)
        # Fit probabilities normalized by total ellipse area. A small
        # variance floor stabilizes the nearly empty tangent pixels.
        jac[:, 2] -= area / a
        jac[:, 4] -= area / b
        predicted = area * density
        weights = 1.0 / np.sqrt(predicted + 2.0)
        error = (measured - predicted) * weights
        design = jac * (weights * density)[:, None]
        gram = design.T @ design
        if np.linalg.cond(gram) > 1.0e7:
            return None
        cov = np.linalg.inv(gram)
        step = cov @ (design.T @ error)
        if np.max(np.abs(step)) < 1.0e-6:
            break
        v = v + step / max(1.0, np.max(np.abs(step)) / 0.6)
        if min(v[2], v[4]) < 0.8 or np.max(np.abs(step)) > 2.0:
            return None
    if len(error) < 8 or np.max(np.abs(step)) > 0.02:
        return None
    chi = float(error @ error / (len(error) - 5))
    r = np.linalg.norm(v[2:]) / np.sqrt(2.0)
    grad = v[2:] / (2 * r)
    sigma = np.sqrt([cov[0, 0], cov[1, 1], grad @ cov[2:, 2:] @ grad])
    return np.r_[v[:2], r], sigma * np.sqrt(max(1.0, chi)), chi


def _measure(image, origin, shape, binning, edge):
    """Return [x, y, radius] and estimated 1-sigma measurement errors in um.

    The origin of the integer count crop is (row, column) in the full
    detector. The camera x axis increases rightward and y increases upward.
    Blank, clipped or saturated images raise ValueError. Model uncertainty
    must be included separately when comparing with simulated responses.
    """
    origin, shape = np.asarray(origin), np.asarray(shape)
    if (
        image.ndim != 2
        or image.dtype != np.uint32
        or image.size == 0
        or binning not in (1, 2, 4, 8, 16)
        or shape.shape != (2,)
        or origin.shape != (2,)
        or not np.all(shape * binning == 4096)
    ):
        raise ValueError("Invalid BM-Ceta counts or geometry.")
    if image.max() == np.iinfo(image.dtype).max:
        raise ValueError("Saturated pupil.")
    if not image.any():
        raise ValueError("Blank pupil.")
    row, col = [np.flatnonzero(np.any(image, axis=j)) for j in (1, 0)]
    if (
        np.any(origin < 0)
        or np.any(origin + image.shape > shape)
        or any(
            start + idx[0] <= 0 or start + idx[-1] >= side - 1
            for start, side, idx in zip(origin, shape, (row, col))
        )
    ):
        raise ValueError("Pupil clipped at the detector boundary.")
    pitch = 14.0 * binning
    origin = origin + [row[0], col[0]]
    a = image[row[0] : row[-1] + 1, col[0] : col[-1] + 1].astype(float)
    n = a.sum()
    v = _moments(a)
    radius = np.linalg.norm(v[2:]) / np.sqrt(2.0)
    moment = np.r_[v[:2], radius]
    # Estimate effective count variance from neighboring interior pixels.
    # This includes packet weighting in sparse direct-ray images.
    x, y = np.arange(a.shape[1]) + 0.5, np.arange(a.shape[0]) + 0.5
    u = (x - v[0]) / v[2]
    t = (y[:, None] - v[1] - v[3] * u) / v[4]
    inner = t * t + u * u < 0.72**2
    inside = inner[:, 1:] & inner[:, :-1]
    fano = 1.0
    if inside.sum() > 12:
        values = a[inner]
        if values.mean() > 0:
            fano = max(1.0, np.mean(np.diff(a, axis=1)[inside] ** 2) / (2 * values.mean()))
    samples = min(n / fano, 1.0e6)
    sigma = np.array([0.5, 0.5, 1.0 / np.sqrt(3.0)]) * radius / np.sqrt(max(1.0, samples))
    solution = moment
    used_edge = False
    if min(a.shape) < 3 or radius < 1.15:
        sigma = np.hypot(sigma, [0.29, 0.29, 0.50])
    elif (
        samples > 3000
        and min(v[2], v[4]) >= 0.9
        and v[2] <= a.shape[1] / 2 + 0.5
        and np.hypot(*v[3:]) <= a.shape[0] / 2 + 0.5
    ):
        fit = _fit(a, v, samples)
        if fit is not None:
            estimate, error, chi = fit
            discrepancy = np.abs(estimate - moment) / np.maximum(sigma, 0.002)
            if edge:
                # The boundary can differ from the density-weighted pupil due
                # to aberrations. Do not impose a COM prior on this estimate.
                if chi <= 12.0 and np.all(error < 0.15 * radius):
                    solution, sigma = estimate, error
                    used_edge = True
            elif chi <= 4.0 and np.all(discrepancy < 3.5):
                solution, sigma = estimate, error
    if edge and not used_edge:
        raise ValueError("No well resolved elliptical edge in this image.")
    result = solution * pitch
    result[:2] = (solution[:2] + origin[::-1] - shape[::-1] / 2) * [pitch, -pitch]
    return result, sigma * pitch


def measure_pupil(image, origin, shape, binning):
    """Measure a pupil in micrometres using an ellipse or intensity moments.

    The image is a uint32 count crop with (row, column) origin and full
    detector shape. Returns (measurement, standard_error), both vectors of
    (x, y, RMS-equivalent radius). The edge fit is used only for compatible
    pupils. Asymmetric beams keep their intensity-weighted moments.
    """
    return _measure(image, origin, shape, binning, edge=False)


def measure_edge(image, origin, shape, binning):
    """Measure an elliptical rim in micrometres, independent of the COM.

    The two output vectors contain (x, y, radius) and standard errors.
    Radius is the root mean square of the ellipse semiaxes. Compare this
    output with a simulated rim, since a distorted pupil can have a different
    intensity-weighted RMS-equivalent radius. Invalid, unresolved or strongly
    nonelliptical images raise ValueError.
    """
    return _measure(image, origin, shape, binning, edge=True)
