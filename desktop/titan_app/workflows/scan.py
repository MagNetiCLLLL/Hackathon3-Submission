"""Single-case, one-variable-at-a-time scans. No fitting or practice labels."""

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from math import isfinite

import numpy as np

from titan_app.environment import HERE
from titan_app.free_model import FreeModel
from titan_app.titan import AcquisitionCounter, Commands, LEVEL_COUNTS, lens_directions, normalised_directions
from titan_app.workflows.workflow import write_json

Axis = tuple[str, str]
HT = ("high_tension", "offset_V")


def control_values(commands):
    values = {(n, "excitation"): v for n, v in commands.lenses.items()}
    for name, (x, y) in commands.deflectors.items():
        values[name, "x"] = x
        values[name, "y"] = y
    values[HT] = commands.ht_volts
    return values


def with_controls(commands, values):
    return replace(commands,
                   lenses={n: values[n, "excitation"] for n in commands.lenses},
                   deflectors={n: (values[n, "x"], values[n, "y"]) for n in commands.deflectors},
                   ht_volts=values[HT])


def packed(values):
    return {f"{name}.{key}": value for (name, key), value in values.items()}


@dataclass(frozen=True)
class ScanPlan:
    level: str
    seed: int
    commands: Commands
    parameters: dict[Axis, float]
    control_steps: dict[Axis, float]
    model_steps: dict[Axis, float]

    def steps(self, kind):
        return {"control": self.control_steps, "model": self.model_steps}[kind]

    def points(self, kind):
        """Each point starts from the full centre vector, never the previous point."""
        if len(self.parameters) != LEVEL_COUNTS[self.level]:
            raise ValueError("This parameter set does not match the selected level.")
        controls = control_values(self.commands)
        centres = controls if kind == "control" else self.parameters
        steps = self.steps(kind)
        if not steps:
            raise ValueError("Select at least one scan axis.")
        for axis, step in steps.items():
            if axis not in centres or not isfinite(step) or step <= 0:
                raise ValueError(f"Invalid scan axis or step: {axis}.")
            for offset in (-1, 1, 0):
                value = centres[axis] + offset * step
                if not isfinite(value):
                    raise ValueError(f"Non-finite value for {axis}.")
                if kind == "control":
                    limits = {"excitation": (0, 2), "x": (-10, 10), "y": (-10, 10),
                              "offset_V": (-20, 20)}
                    lo, hi = limits[axis[1]]
                    if not lo <= value <= hi:
                        raise ValueError(f"{axis[0]}.{axis[1]} must stay within [{lo}, {hi}].")
                    commands = with_controls(self.commands, controls | {axis: value})
                    params = self.parameters
                else:
                    commands = self.commands
                    params = self.parameters | {axis: value}
                    for (name, key), v in params.items():
                        if not isfinite(v) or (key == "hysteresis" and abs(v) >= 1) or (
                                key in ("gain", "half_width_mm", "gain_mT_per_unit") and v <= 0):
                            raise ValueError(f"Invalid model value for {name}.{key}.")
                yield axis, offset, value, commands, params


def check_budget(count, budget, required):
    AcquisitionCounter.from_info(dict(acquisitions=count, budget=budget)).require(required)


def run_scan(plan, kind, session=None, *, root=HERE / "runs" / "scans",
             lens_history=(), normalisation=0, progress=None, stop=None, on_preview=None):
    """Scan each L3 point from the selected side, or follow its natural path at zero."""
    if plan.level != "L3":
        normalisation = 0
    if isinstance(normalisation, bool) or normalisation not in (-1, 0, 1):
        raise ValueError("Lens normalisation must be -1, 0 or 1.")
    points = list(plan.points(kind))
    model = None
    if kind == "control":
        info = session.info()
        if (info["level"], info["seed"]) != (plan.level, plan.seed):
            raise ValueError("The scan belongs to a different challenge.")
        session.counter.require(len(points))
        hidden = session.column.hidden_parameters()
    else:
        model = FreeModel()
        hidden = model.prepare(plan.level, lens_history)["hidden"]
    if plan.parameters.keys() != {(n, k) for n, keys in hidden.items() for k in keys}:
        raise ValueError("The scan contains parameters outside this challenge.")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    folder = root / f"{plan.level}_s{plan.seed}_{kind}_{stamp}"
    folder.mkdir(parents=True)
    log = dict(level=plan.level, seed=plan.seed, kind=kind, status="running",
               commands=asdict(plan.commands), parameters=packed(plan.parameters),
               control_steps=packed(plan.control_steps), model_steps=packed(plan.model_steps),
               points=[], planned=len(points), lens_history=lens_history)
    if plan.level == "L3":
        log["normalisation"] = normalisation
    path = folder / "manifest.json"

    def save_progress():
        if model:
            log.update(noise_seed=0, simulations=len(log["points"]))
        else:
            counter = session.counter
            log.update(start=info["acquisitions"], end=counter.used if counter else None,
                       limit=counter.limit if counter else None,
                       remaining=counter.remaining if counter else None)
        write_json(path, log)

    save_progress()
    try:
        for i, ((name, key), offset, value, commands, params) in enumerate(points, 1):
            if model:
                options = ({"directions": normalised_directions(commands.lenses, normalisation)}
                           if normalisation else {})
                frame = model.acquire(commands, params, noise_seed=0, **options)
            else:
                options = {"normalisation": normalisation} if normalisation else {}
                frame = session.acquire(commands, **options)
            filename = f"{i:03}.npz"
            np.savez_compressed(folder / filename, image=frame.shot["image"])
            point = dict(name=name, key=key, value=value, offset=offset, file=filename, count=frame.count)
            if plan.level == "L3":
                # Record actual directions, including one-sided endpoints and natural reversals.
                point["lens_directions"] = (model.snapshot()["lens_directions"] if model else
                                            lens_directions(frame.commands.lenses, session.lens_history))
            log["points"].append(point)
            save_progress()
            if control_values(frame.commands) != control_values(commands):
                raise RuntimeError("Applied commands differ from the planned scan.")
            if on_preview is not None:
                image = frame.count, frame.shot
                if model:
                    on_preview(free=image)
                else:
                    on_preview(image)
            if progress:
                progress(i, len(points), name, key)
            if offset == 0 and stop and stop.is_set():
                break
        log["status"] = "complete" if i == len(points) else "stopped"
        save_progress()
        return folder, None if model else frame
    except Exception as exc:
        log.update(status="incomplete", error=str(exc))
        save_progress()
        raise
    finally:
        if model:
            model.close()
