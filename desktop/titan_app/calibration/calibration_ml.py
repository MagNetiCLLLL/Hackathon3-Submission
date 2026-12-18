"""Learn isolated lens response curves using public forward simulations."""

from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

from titan_app.calibration.calibration_optics import Optics
from titan_app.calibration.calibration_plan import C3, GUN, OPTICS, STEER, l2_plan

LENS_KEYS = ("gain", "half_width_mm", "z_mm")


def _ratio(xy, cmd, drift):
    name, = [n for n, xy0 in cmd.deflectors.items() if any(xy0)]
    amp = cmd.deflectors[name][0]
    return complex(*xy[:2]) / (amp * drift[name])


def features(rows, drift):
    features = []
    for cmd, y in rows:
        q = _ratio(y, cmd, drift)
        features.extend((q.real, q.imag))
    return np.asarray(features)


def prepare(nominal, defaults, db, progress=None, stop=None, size=256, *, reduced_c3=False, observed=None):
    plan = l2_plan(defaults, reduced_c3=reduced_c3)
    steps = [s for s in plan if s.sign == 1 and s.group in (*OPTICS, GUN, *STEER)]
    model = Optics(nominal)
    from mlm3.column_oracle.score import prior_sigma

    drift = {}
    for s in steps:
        if s.mode == "drift":
            setting = s.commands.deflectors[s.group][0]
            drift[s.group] = complex(*model.predict(s.commands, {})[:2]) / setting
    models = {}
    if observed is not None:
        observed_drift = {r.group: r.cmd for r in observed if r.mode == "drift"}
    for name in OPTICS:
        if observed is None:
            commands = [s.commands for s in steps if s.group == name]
        else:
            # A reduced or missing drift changes the normalization for every
            # dependent probe. Use the physical fit alone for those blocks.
            commands = [r.cmd for r in observed if r.group == name]
            coils = {n for cmd in commands for n, xy in cmd.deflectors.items() if any(xy)}
            if not commands or any(observed_drift.get(s.group) != s.commands for s in steps
                                   if s.mode == "drift" and s.group in coils):
                continue
        design = {n: {k: round(v, 11) if isinstance(v, float) else v for k, v in ref.items()}
                  for n, ref in nominal.items()}
        source = json.dumps([design, LENS_KEYS, [asdict(cmd) for cmd in commands], "odd/drift/v3"],
                            sort_keys=True).encode()
        key = f"optics/{name}/" + sha256(source).hexdigest()[:20]
        ref = nominal[name]

        def forward(z):
            params = {name: {k: ref[k] + v * prior_sigma(k, ref) for k, v in zip(LENS_KEYS, z)}}
            return features([(cmd, model.predict(cmd, params)) for cmd in commands], drift)

        def update(done, total):
            if progress:
                progress(done, total, f"Training response model  /  {name}")
        count = max(1, size // 2) if name == C3 else size
        models[name] = db.prepare(key, 3, forward, count, stop=stop, progress=update)
    return models
