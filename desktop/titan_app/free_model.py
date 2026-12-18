"""Independent BM-Ceta simulation using the public nominal Titan design."""

from dataclasses import replace
from math import isclose, isfinite, pi

import numpy as np

from titan_app.calibration.calibration_optics import Optics
from titan_app.calibration.calibration_plan import AP
from titan_app.environment import configure
from titan_app.titan import BINNING, BINNINGS, EXPOSURE_MS, Commands, Frame


class FreeModel:
    """Own a local forward model, with no connection to the challenge session."""

    def __init__(self):
        self.close()

    def close(self):
        self._model = None
        self._reference = None
        self._reference_commands = None
        self._defaults = None
        self._parameters = {}
        self._positions = {}
        self._directions = {}
        self._count = 0

    def prepare(self, level, lens_history=()):
        """Build one local column, without rendering or opening a challenge."""
        self.close()
        configure()
        from mlm3.column_oracle.identifiability import NominalModel

        model = NominalModel(level)
        elements = model.elements()
        nominal = model.nominal()
        hidden = model.hidden_parameters()
        self._parameters = {
            (name, key): 0.0 if key == "hysteresis" else nominal[name][key]
            for name, keys in hidden.items() for key in keys
        }
        self._defaults = Commands(
            {e["name"]: e["value"] for e in elements if e["kind"] == "lens"},
            {e["name"]: tuple(e["value"]) for e in elements if e["kind"] == "deflector"},
            True, 0.0, EXPOSURE_MS, BINNING,
        )
        self._model = model
        # Reference optics never see user commands or their hysteresis history.
        self._reference = Optics(nominal)
        self._reference_commands = replace(
            self._defaults, lenses=dict.fromkeys(self._defaults.lenses, 1.),
            deflectors=dict.fromkeys(self._defaults.deflectors, (0., 0.)),
        )
        self._install(self._parameters)
        self._positions = dict(self._defaults.lenses)
        self._directions = dict.fromkeys(self._positions, 1)
        for name, value in lens_history:
            self._set_lens(name, value)
        self._level = level
        return {"info": {"level": level, "seed": None}, "elements": elements,
                "nominal": nominal, "hidden": hidden, "defaults": self._defaults}

    def start(self, lenses=None, directions=None):
        # Build the complete public design and render only the requested setting.
        design = self.prepare("L3")
        return design, self.reset(self._parameters, lenses, directions)

    def _set_lens(self, name, value):
        applied = self._model.set_lens(name, value)
        previous = self._positions[name]
        if applied != previous:
            self._directions[name] = 1 if applied > previous else -1
        self._positions[name] = applied
        return applied

    def snapshot(self):
        """Return the physical inputs and last excitation directions of this local model."""
        return {"physical": self._parameters.copy(), "lens_directions": self._directions.copy()}

    def restore_lenses(self, excitations, directions):
        """Recreate approach directions using only public commands on the local model."""
        for name, value in excitations.items():
            previous = self._positions[name]
            approach = self._directions[name] if previous == value else (1 if value > previous else -1)
            if approach != directions[name]:
                self._set_lens(name, 0.0 if directions[name] > 0 else 2.0)
            self._set_lens(name, value)

    def _install(self, parameters):
        """Define 1 nA at this candidate's initial, positive-approach setting."""
        values = {}
        for (name, key), value in parameters.items():
            values.setdefault(name, {})[key] = value
        optics = self._reference
        optics.apply(self._reference_commands, values, 1)
        aperture = optics.elements[AP]
        matrix, _ = optics.rs._paraxial_map(optics.scope.source.z, aperture.z)
        # The angle-to-position block maps source solid angle to aperture area.
        jacobian = abs(np.linalg.det(matrix[:2, 2:]))
        if not isfinite(jacobian) or jacobian <= 0.:
            raise ValueError("Invalid C2 reference transfer matrix.")
        omega = pi * (aperture.params["diameter"] / 2) ** 2 / jacobian
        if not isfinite(omega) or omega <= 0.:
            raise ValueError("Invalid C2 reference solid angle.")
        self._model.set_params(parameters)
        # NominalModel.set_params retains the constructor's reference. Replace
        # it on our local copy before generating electrons or sampling noise.
        self._model._I0_omega = omega
        self._parameters = parameters

    def _apply_parameters(self, parameters):
        if self._model is None:
            raise RuntimeError("Start the free model before acquiring a frame.")
        if parameters.keys() != self._parameters.keys():
            raise ValueError(f"Expected exactly {len(self._parameters)} physical parameters.")
        changes = {}
        for (name, key), value in parameters.items():
            value = float(value)
            if not isfinite(value):
                raise ValueError(f"{name}.{key} must be finite.")
            if key in ("half_width_mm", "gain", "gain_mT_per_unit") and value <= 0:
                raise ValueError(f"{name}.{key} must be positive.")
            if key == "hysteresis" and abs(value) >= 1:
                raise ValueError(f"{name}.hysteresis must be a fraction between -1 and 1.")
            # Ignore rounding from SI-to-mm conversion to preserve cached transfer maps.
            if not isclose(value, self._parameters[name, key], rel_tol=1e-14):
                changes[name, key] = value
        if changes:
            self._install(self._parameters | changes)

    def acquire(self, commands: Commands, parameters, noise_seed=None, directions=None):
        """Use an optional seed for camera sampling only, leaving the physical design intact."""
        if commands.binning not in BINNINGS or not (0 < commands.exposure_ms < float("inf")):
            raise ValueError("Select a valid binning and a positive finite exposure.")
        self._apply_parameters(parameters)
        model = self._model
        if directions is not None:
            self.restore_lenses(commands.lenses, directions)
            lenses = self._positions.copy()
        else:
            lenses = {name: self._set_lens(name, v) for name, v in commands.lenses.items()}
        coils = {name: model.set_deflector(name, *xy) for name, xy in commands.deflectors.items()}
        applied = Commands(lenses, coils, model.set_specimen(commands.specimen),
                           model.set_ht_offset(commands.ht_volts), commands.exposure_ms, commands.binning)
        return self._capture(applied, noise_seed)

    def reset(self, parameters, lenses=None, directions=None):
        commands = self._defaults if lenses is None else replace(self._defaults, lenses=lenses)
        return self.acquire(commands, parameters, directions=directions)

    def _capture(self, commands, noise_seed=None):
        shot = self._model.acquire(exposure_s=commands.exposure_ms / 1000, binning=commands.binning,
                                   seed=noise_seed)
        self._count += 1
        return Frame(self._level, None, self._count, None, commands, shot)
