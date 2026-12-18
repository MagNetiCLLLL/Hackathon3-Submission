"""Independent L1 forward model for the isolated-lens protocol.

The only geometry input is the public drawing and the nominal() readback.
No challenge object, challenge seed or sampled camera noise is used here.
"""

import math

import numpy as np

from titan_app.environment import configure
from titan_app.solvers.l1_protocol import COILS, ILLUMINATION, LENSES, LOW, UP


class BeamModel:
    """Predict a detector centroid in micrometres for a symmetric open beam."""

    def __init__(self, nominal, rim=4):
        configure()
        from mlm3 import edmore

        root = edmore.setup()
        from emtwin.MicroscopeBuilder import build, load_tree
        from emtwin.RaySim import RaySim, Rays

        self.nominal = nominal
        path = root / "vendor/talos-twin/nexus/titan_3217_tem.yaml"
        scope = build(load_tree(str(path)))
        self.elements = {e.name: e for e in scope.elements}
        for e in scope.elements:
            if e.model == "glaser":
                e.params["peak_field"] = 0.0
            elif e.model == "multipole":
                e.params["field_x"] = e.params["field_y"] = 0.0
        self.elements["c2_lens"].params["peak_field"] = ILLUMINATION * nominal["c2_lens"]["peak_field_T_at_1"]
        self.plane = [(scope.detector("bm_ceta").z, "camera")]
        self.rs = RaySim(scope, rtol=1e-9)
        # A ring at R/sqrt(2) integrates a uniform disc's second moments.
        # Four symmetric points also cancel odd moments through degree three.
        # This samples a local copy of the known upstream column only once.
        beam = self.rs.point_source_rays("c2_aperture", n_grid=1, n_rim=rim,
                                         fill=1 / (math.sqrt(2) * .999))
        start = .75
        incident, alive = self.rs.trace(beam, planes=[(start, "in")], apertures=False).at("in")
        if not alive.all():
            raise ValueError("Invalid public upstream model.")
        self.rays = Rays(start, incident[-rim:].copy(), np.zeros(rim), np.ones(rim), np.zeros((rim, 2)))
        self.calls = 0

    def predict(self, cmd, params):
        if (cmd.specimen or cmd.ht_volts or cmd.lenses["c2_lens"] != ILLUMINATION
                or any(cmd.lenses[n] for n in cmd.lenses if n not in (*LENSES, "c2_lens"))
                or any(cmd.deflectors["gun_deflector"])):
            raise ValueError("The L1 centroid model only supports the specified open-beam illumination.")
        for name in LENSES + COILS:
            element = self.elements[name]
            values = params[name]
            element.z = values["z_mm"] * .001
            element.center[2] = element.z
            if name in LENSES:
                element.params["half_width"] = values["half_width_mm"] * .001
                element.params["peak_field"] = (self.nominal[name]["peak_field_T_at_1"]
                                                * cmd.lenses[name] * values["gain"])
        for name in (UP, LOW, *COILS):
            xy = cmd.deflectors[name]
            ref = params.get(name, self.nominal[name])
            field = complex(*xy) * .001 * ref["gain_mT_per_unit"]
            theta = math.radians(ref["rotation_deg"])
            field *= complex(math.cos(theta), math.sin(theta))
            e = self.elements[name]
            e.params["field_y"], e.params["field_x"] = field.real, -field.imag
        self.rs.refresh()
        self.calls += 1
        result, alive = self.rs.trace(self.rays, planes=self.plane, apertures=False).at("camera")
        if not alive.all() or not np.isfinite(result).all():
            raise ValueError("Local model lost a ray.")
        return result[:, :2].mean(axis=0) * 1e6
