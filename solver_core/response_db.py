"""Reusable forward sweeps and multi-output regression in standardized prior units.

The caller defines the forward model and owns its signature. Include the optics
version, field order, controls, fixed settings and observable definition in the
key. A signature can be shared by different sessions with identical physics.
Only synthetic forward pairs are exported. Local run notes stay in SQLite.
"""

import json
from operator import index
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.stats import qmc


_FORMAT = "titan-sobol-prior-v1"
_LIMIT = 2.5
_METHODS = ("local_ridge", "quadratic_ridge", "nearest", "nominal")


def _design(n, ndim):
    # Prefix-stable for arbitrary sweep sizes, including interrupted sweeps.
    sampler = qmc.Sobol(ndim, scramble=True, seed=271828)
    return (sampler.random_base2((n - 1).bit_length())[:n] * 2. - 1.) * _LIMIT


def _vector(values, size=None):
    a = np.asarray(values, dtype="<f8")
    if a.ndim != 1 or not a.size or (size is not None and a.size != size) or not np.isfinite(a).all():
        raise ValueError(f"Expected a nonempty finite vector of length {size or 'determined by the first sample'}.")
    return a


def _stopped(stop):
    if stop is not None and stop.is_set():
        raise InterruptedError("Response training stopped. Completed samples are saved.")


def _features(x):
    """Linear and unique quadratic terms. The intercept is handled separately."""
    i, j = np.triu_indices(x.shape[-1])
    return np.concatenate((x, x[..., i] * x[..., j]), axis=-1)


def _ridge(x, y, weights):
    """Weighted ridge with an unpenalized intercept and multiple outputs."""
    w = weights / weights.sum()
    x0, y0 = w @ x, w @ y
    xc = x - x0
    xtw = xc.T * w
    gram = xtw @ xc
    gram.flat[::len(gram) + 1] += 1e-7
    beta = np.linalg.solve(gram, xtw @ (y - y0))
    return y0 - x0 @ beta, beta


def _neighbors(x, query, count):
    dx = x - query
    d2 = np.einsum("ij,ij->i", dx, dx)
    order = np.argsort(d2)[:count]
    weights = np.exp(-3. * d2[order] / max(d2[order[-1]], 1e-16))
    return order, weights


class _Regression:
    """Learn inverse maps and a local forward surrogate from a single training split."""

    def __init__(self, x, y):
        self.x, self.y = x, y
        self.center = y.mean(axis=0)
        self.scale = y.std(axis=0)
        self.scale[np.ptp(y, axis=0) == 0.] = 1.
        z = (y - self.center) / self.scale
        # Partial whitening limits the effect of multiple measurements of the
        # same response and keeps weak independent directions in the search.
        _, s, vt = np.linalg.svd(z, full_matrices=False)
        self.projection = vt.T / np.sqrt(s**2 / len(x) + 1e-4)
        self.embedding = z @ self.projection
        # Restrict the number of quadratic features for small data sets.
        self.components = max(1, min(2 * x.shape[1] + 2, int(np.sqrt(len(x))) - 1))
        features = _features(self.embedding[:, :self.components])
        self.offset, self.beta = _ridge(features, x, np.ones(len(x)))

    def inverses(self, y):
        z = ((y - self.center) / self.scale) @ self.projection
        ids, weights = _neighbors(self.embedding, z, max(24, 4 * self.x.shape[1]))
        local, _ = _ridge(self.embedding[ids] - z, self.x[ids], weights)
        poly = self.offset + _features(z[:self.components]) @ self.beta
        pred = np.stack([local, poly, self.x[ids[0]], np.zeros(self.x.shape[1])])
        return np.clip(pred, -_LIMIT, _LIMIT), ids

    def forward(self, params):
        """Approximate the camera response using a locally weighted polynomial."""
        x = _vector(params, self.x.shape[1])
        size = (x.size + 1) * (x.size + 2) // 2
        ids, weights = _neighbors(self.x, x, max(24, 2 * size))
        basis = self.x[ids] - x
        if len(ids) >= size:
            basis = _features(basis)
        intercept, _ = _ridge(basis, self.y[ids], weights)
        return intercept


class ResponseModel(_Regression):
    """Cross-validated initializer. A full physical fit should refine its predictions."""

    def __init__(self, key, x, y, stop=None):
        super().__init__(x, y)
        self.key = key
        n = len(x)
        self.metrics = dict(samples=n, ndim=x.shape[1], response_dim=y.shape[1],
                            cv_folds=0, method="local_ridge")
        self.order = np.arange(len(_METHODS))
        if n < 4:
            return
        # Shuffling avoids the structure induced by decimating a Sobol sequence.
        splits = np.array_split(np.random.default_rng(1234).permutation(n), 4)
        errors = np.empty((n, len(_METHODS), x.shape[1]))
        forward_errors = []
        for valid in splits:
            _stopped(stop)
            train = np.ones(n, dtype=bool)
            train[valid] = False
            reg = _Regression(x[train], y[train])
            for j, i in enumerate(valid):
                if j % 16 == 0:
                    _stopped(stop)
                errors[i] = reg.inverses(y[i])[0] - x[i]
                if j < 16:
                    forward_errors.append((reg.forward(x[i]) - y[i]) / reg.scale)
        rms = np.sqrt(np.mean(errors**2, axis=(0, 2)))
        self.order = np.argsort(rms, kind="stable")
        best = int(self.order[0])
        self.metrics.update(
            cv_folds=len(splits), method=_METHODS[best], cv_rmse=float(rms[best]),
            cv_rmse_by_method=dict(zip(_METHODS, rms.tolist())),
            cv_rmse_by_parameter=np.sqrt(np.mean(errors[:, best]**2, axis=0)).tolist(),
            cv_mae=float(np.mean(np.abs(errors[:, best]))),
            cv_forward_nrmse=float(np.sqrt(np.mean(np.square(forward_errors)))),
            cv_forward_count=len(forward_errors),
        )

    def candidates(self, response):
        """Rank learned starts by validation RMSE, then include nearby sampled points."""
        y = _vector(response, self.y.shape[1])
        preds, ids = self.inverses(y)
        choices = np.vstack((preds[self.order], self.x[ids[1:4]]))
        # Keep order while avoiding redundant calls to the physical model.
        _, idx = np.unique(choices, axis=0, return_index=True)
        return choices[np.sort(idx)]

    def predict(self, response):
        return self.candidates(response)[0]


class ResponseDB:
    """Incremental SQLite store. Open one connection per worker thread."""

    def __init__(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=30.)
        self.db.executescript("""
            PRAGMA foreign_keys = ON;
            CREATE TABLE IF NOT EXISTS sweeps (
                signature TEXT PRIMARY KEY, sampler TEXT NOT NULL,
                ndim INTEGER NOT NULL, outputs INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS samples (
                signature TEXT NOT NULL REFERENCES sweeps(signature),
                idx INTEGER NOT NULL, parameters BLOB NOT NULL, response BLOB NOT NULL,
                PRIMARY KEY(signature, idx)
            ) WITHOUT ROWID;
            CREATE TABLE IF NOT EXISTS run_log (
                id INTEGER PRIMARY KEY, signature TEXT NOT NULL, metadata TEXT NOT NULL,
                created_utc TEXT DEFAULT CURRENT_TIMESTAMP
            );
        """)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.db.close()

    def log_run(self, key, metadata):
        """Record a JSON diagnostic for an experiment, outside the training set."""
        with self.db:
            self.db.execute("INSERT INTO run_log(signature, metadata) VALUES(?, ?)",
                            (key, json.dumps(metadata, allow_nan=False)))

    def _shape(self, key):
        if not isinstance(key, str) or not key.strip():
            raise ValueError("A nonempty experiment signature is required.")
        row = self.db.execute("SELECT sampler, ndim, outputs FROM sweeps WHERE signature=?", (key,)).fetchone()
        if not row:
            return None
        if row[0] != _FORMAT:
            raise ValueError("Incompatible training design. Supply a new signature.")
        return row[1:]

    def _read(self, key):
        shape = self._shape(key)
        if shape is None:
            raise KeyError(key)
        rows = self.db.execute("SELECT idx, parameters, response FROM samples WHERE signature=? ORDER BY idx",
                               (key,)).fetchall()
        x = np.empty((len(rows), shape[0]))
        y = np.empty((len(rows), shape[1]))
        for i, (idx, a, b) in enumerate(rows):
            if idx != i or len(a) != x.shape[1] * 8 or len(b) != y.shape[1] * 8:
                raise ValueError("Training rows are incomplete or corrupted.")
            x[i], y[i] = np.frombuffer(a, "<f8"), np.frombuffer(b, "<f8")
        if not len(rows) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Empty or invalid response data.")
        return x, y

    def _append(self, key, shape, rows):
        self.db.execute("INSERT OR IGNORE INTO sweeps VALUES(?, ?, ?, ?)", (key, _FORMAT, *shape))
        if self._shape(key) != shape:
            raise ValueError("Training dimensions do not match the stored signature.")
        for idx, a, b in rows:
            cur = self.db.execute("INSERT OR IGNORE INTO samples VALUES(?, ?, ?, ?)", (key, idx, a, b))
            if not cur.rowcount:
                old = self.db.execute("SELECT parameters, response FROM samples WHERE signature=? AND idx=?",
                                      (key, idx)).fetchone()
                if old[0] != a or not np.allclose(np.frombuffer(old[1], "<f8"), np.frombuffer(b, "<f8"),
                                                  rtol=1e-9, atol=1e-11):
                    raise ValueError("Conflicting samples. Use a different experiment signature.")

    def load(self, key):
        return ResponseModel(key, *self._read(key))

    def prepare(self, key, ndim, forward, n, stop=None, progress=None):
        """Fill to at least n samples, then train on all rows stored for this signature.

        The callback receives (completed, requested). Parameters use prior units
        within ±2.5. A cancellation saves the current batch before raising.
        """
        ndim, n = index(ndim), index(n)
        if n < 1 or ndim < 1:
            raise ValueError("Expected a positive number of samples and parameters.")
        shape = self._shape(key)
        if shape is not None and shape[0] != ndim:
            raise ValueError("Parameter dimension changed for an existing signature.")
        done = self.db.execute("SELECT count(*) FROM samples WHERE signature=?", (key,)).fetchone()[0]
        _stopped(stop)
        if progress:
            progress(min(done, n), n)
        if done < n:
            design = _design(n, ndim)
            pending = []
            try:
                for i in range(done, n):
                    _stopped(stop)
                    y = _vector(forward(design[i].copy()), shape[1] if shape else None)
                    shape = ndim, len(y)
                    pending.append((i, design[i].astype("<f8", copy=False).tobytes(), y.tobytes()))
                    if len(pending) == 16:
                        rows, pending = pending, []
                        with self.db:
                            self._append(key, shape, rows)
                    if progress:
                        progress(i + 1, n)
            finally:
                if pending:
                    with self.db:
                        self._append(key, shape, pending)
        _stopped(stop)
        return ResponseModel(key, *self._read(key), stop=stop)

    def export_npz(self, path, keys=None):
        """Write a portable, pickle-free training archive and return its sample count."""
        if keys is None:
            keys = [r[0] for r in self.db.execute("SELECT signature FROM sweeps ORDER BY signature")]
        keys = list(dict.fromkeys([keys] if isinstance(keys, str) else keys))
        data = dict(format=np.array(_FORMAT), keys=np.asarray(keys, dtype=str))
        total = 0
        for i, key in enumerate(keys):
            x, y = self._read(key)
            data[f"x{i}"], data[f"y{i}"] = x, y
            total += len(x)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = NamedTemporaryFile(dir=path.parent, delete=False)
        name = Path(tmp.name)
        try:
            with tmp:
                np.savez_compressed(tmp, **data)
            name.replace(path)
        finally:
            name.unlink(missing_ok=True)
        return total

    def import_npz(self, path):
        """Merge a portable training archive atomically without replacing existing rows."""
        added = 0
        with np.load(path, allow_pickle=False) as data, self.db:
            if data["format"].item() != _FORMAT or data["keys"].ndim != 1:
                raise ValueError("Unsupported response archive.")
            for i, key in enumerate(data["keys"].tolist()):
                self._shape(key)
                x, y = data[f"x{i}"], data[f"y{i}"]
                if (x.ndim != 2 or y.ndim != 2 or not x.size or not y.size or len(x) != len(y)
                        or not np.isfinite(y).all() or not np.array_equal(x, _design(*x.shape))):
                    raise ValueError("Invalid training pairs or incompatible Sobol sequence.")
                rows = [(j, a.astype("<f8", copy=False).tobytes(), b.astype("<f8", copy=False).tobytes())
                        for j, (a, b) in enumerate(zip(x, y))]
                before = self.db.execute("SELECT count(*) FROM samples WHERE signature=?", (key,)).fetchone()[0]
                self._append(key, (x.shape[1], y.shape[1]), rows)
                added += max(0, len(rows) - before)
        return added
