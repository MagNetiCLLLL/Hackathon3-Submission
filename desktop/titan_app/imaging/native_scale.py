"""Derive aligned count images at several resolutions from one saved camera frame."""

from numbers import Integral

import numpy as np


def _pair(values):
    values = np.asarray(values)
    if (values.shape != (2,) or values.dtype.kind not in "iu"
            or np.any(values < 0) or np.any(values > 4096)):
        raise ValueError("Expected a detector coordinate pair between 0 and 4096.")
    return values.astype(np.int64, copy=False)


def rebin_crop(image, origin, shape, factor):
    """Sum a count crop by a relative factor and return counts, origin and full shape.

    Coordinates are (row, column) in the input detector grid. Missing pixels are
    zero. Each block starts on the full detector grid even if the crop cuts it
    in the middle. Multiply the input pixel pitch by factor for this view.
    Views of one acquisition are correlated and share the same exposure.
    """
    if not isinstance(factor, Integral) or isinstance(factor, bool) or factor not in (1, 2, 4, 8, 16):
        raise ValueError("Expected a relative bin factor of 1, 2, 4, 8 or 16.")
    factor = int(factor)
    a = np.asarray(image)
    origin, shape = _pair(origin), _pair(shape)
    if np.any(shape == 0) or np.any(shape % factor):
        raise ValueError("Full detector dimensions must be positive multiples of the bin factor.")
    if a.ndim != 2 or a.dtype.kind not in "iu" or (a.dtype.kind == "i" and np.any(a < 0)):
        raise ValueError("Expected a two-dimensional array of nonnegative integer counts.")
    if np.any(origin + a.shape > shape):
        raise ValueError("Crop lies outside the detector.")
    if not a.size:
        return np.empty((0, 0), np.uint64), origin // factor, shape // factor

    # Every 4096-square uint32 camera frame fits in uint64, including its sum.
    # Guard externally supplied 64-bit data before performing any reductions.
    maximum = np.iinfo(np.uint64).max
    if a.dtype.itemsize >= 8 and int(a.max()) > maximum // a.size:
        if sum(map(int, a.flat)) > maximum:
            raise OverflowError("Total detector counts exceed uint64.")
    if factor == 1:
        return a.astype(np.uint64, copy=False), origin, shape

    # Sum columns first to keep the intermediate array small. A partial first
    # block starts at the first saved pixel. The final block ends at the crop.
    for axis in (1, 0):
        starts = np.arange(-(origin[axis] % factor), a.shape[axis], factor, dtype=np.intp)
        starts[0] = 0
        a = np.add.reduceat(a, starts, axis=axis, dtype=np.uint64)
    return a, origin // factor, shape // factor


def pooled_counts(image, origin, shape, size=256):
    """Return a full square uint64 count grid for feature extraction or display."""
    shape = _pair(shape)
    if (not isinstance(size, Integral) or isinstance(size, bool) or size <= 0
            or shape[0] != shape[1] or shape[0] % int(size)):
        raise ValueError("The requested size must divide the square detector grid.")
    size = int(size)
    counts, (y, x), _ = rebin_crop(image, origin, shape, int(shape[0]) // size)
    result = np.zeros((size, size), dtype=np.uint64)
    result[y:y + counts.shape[0], x:x + counts.shape[1]] = counts
    return result


def scale_features(image, origin, shape):
    """Describe each available detector grid. Absent scales are never upsampled.

    Report the raw centroid and the radial RMS about it in detector micrometres.
    No subtraction of a quantisation term, Gaussian blur or brightness stretch.
    An empty exposure has counts but no assigned spatial location.
    """
    origin, shape = _pair(origin), _pair(shape)
    if shape[0] != shape[1] or shape[0] not in (256, 512, 1024, 2048, 4096):
        raise ValueError("Expected a supported square detector.")
    total = int(np.sum(image, dtype=np.uint64))
    for b in (1, 2, 4, 8, 16):
        if shape[0] // b < 256:
            break
        a, start, grid = rebin_crop(image, origin, shape, b)
        if int(a.sum()) != total:
            raise ArithmeticError("Software binning changed the total count.")
        width = int(grid[0])
        if not total:
            yield width, 0, None, None, None, None, 0
            continue
        pitch = 57344.0 / width
        center = []
        variance = 0.
        for axis in (1, 0):
            weights = a.sum(axis=1-axis, dtype=float) / total
            pos = (np.arange(a.shape[axis]) + start[axis] + .5 - width / 2) * pitch
            mu = float(weights @ pos)
            center.append(mu)
            variance += float(weights @ (pos - mu) ** 2)
        yield (width, total, center[0], -center[1], variance**.5, int(a.max()) / total,
               int(np.count_nonzero(a)))
