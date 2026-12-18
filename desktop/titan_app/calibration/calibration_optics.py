"""Public-design beam propagation for the L2 and L3 calibrated steering experiments."""

from functools import lru_cache
from math import cos, sin, radians, sqrt

import numpy as np

from titan_app.calibration.calibration_plan import ALL, AP, C1, C2, C3, GUN, STEER
from titan_app.environment import configure


class Optics:
    """Integrate a uniform disk using two radial nodes of an independent emtwin column."""

    def __init__(self, nominal):
        configure()
        from mlm3 import edmore

        root = edmore.setup()
        from emtwin.MicroscopeBuilder import build, load_tree
        from emtwin.RaySim import RaySim, Rays

        self.nominal = nominal
        self.scope = build(load_tree(str(root / "vendor/talos-twin/nexus/titan_3217_tem.yaml")))
        self.elements = {e.name: e for e in self.scope.elements}
        for name in ALL:
            self.elements[name].params["peak_field"] = 0.
        for name in (GUN, *STEER):
            self.elements[name].params.update(field_x=0., field_y=0.)
        self.plane = [(self.scope.detector("bm_ceta").z, "camera")]
        self.rs = RaySim(self.scope, rtol=1e-8)
        self.Rays = Rays
        self.calls = 0
        self._start = .765
        self._pupil = lru_cache(maxsize=128)(self._pupil)
        self._prefix = lru_cache(maxsize=192)(self._prefix)

    def _bundle(self):
        # For t = (r/R)^2 uniform on [0,1], weights (1/4,3/4) at t=(0,2/3)
        # integrate both t and t^2 exactly. This retains the leading aberration
        # term in beam radius as well as the centroid of an off-axis beam.
        fill = sqrt(2/3) / .999
        r = self.rs.point_source_rays(AP, n_grid=1, n_rim=4, fill=fill)
        if not np.isfinite(r.states).all():
            # A hard fringe cutoff can stall the adaptive ray integrator.
            # Retry with a fine fixed step and exactly the same physical geometry.
            solver = type(self.rs)(self.scope, method="rk4", h_frac=.0125)
            r = solver.point_source_rays(AP, n_grid=1, n_rim=4, fill=fill)
        return self.Rays(r.z0, r.states[-5:].copy(), np.zeros(5), np.ones(5), np.zeros((5, 2)))

    def _pupil(self, height):
        bundle = self._bundle()
        incident, _ = self.rs.trace(bundle, planes=[(self._start, "in")], apertures=False).at("in")
        return self.Rays(self._start, incident, np.zeros(5), np.ones(5), np.zeros((5, 2)))

    def _prefix(self, key):
        return self._bundle()

    def apply(self, cmd, params, branch):
        for name in (*ALL, AP, GUN, *STEER):
            e = self.elements[name]
            ref = self.nominal[name]
            v = params.get(name, ref)
            e.z = float(v["z_mm"]) * .001
            e.center[2] = e.z
            if name in ALL:
                field = ref["peak_field_T_at_1"] * cmd.lenses[name] * v["gain"]
                e.params["peak_field"] = field * (1. + branch * v.get("hysteresis", 0.))
                e.params["half_width"] = float(v["half_width_mm"]) * .001
            elif name != AP:
                x, y = cmd.deflectors[name]
                a = radians(v["rotation_deg"])
                g = v["gain_mT_per_unit"] * .001
                e.params.update(field_y=g*(x*cos(a) - y*sin(a)), field_x=-g*(x*sin(a) + y*cos(a)))
        self.rs.refresh()
        self.calls += 1

    def _points(self, cmd, params, branch=0):
        if cmd.specimen or cmd.ht_volts:
            raise ValueError("Centroid responses require an open beam at nominal HT.")
        self.apply(cmd, params, branch)
        ap = self.elements[AP].z
        if not any(cmd.deflectors[GUN]) and not any(cmd.lenses[n] for n in (C1, C2, C3)):
            rays = self._pupil(ap)
        else:
            key = [ap]
            for name in (C1, C2, C3, GUN):
                e = self.elements[name]
                if name == GUN:
                    key.extend((e.z, e.params["field_x"], e.params["field_y"]))
                elif cmd.lenses[name]:
                    key.extend((name, e.z, e.params["peak_field"], e.params["half_width"]))
            rays = self._prefix(tuple(key))
        end, alive = self.rs.trace(rays, planes=self.plane, apertures=False).at("camera")
        if not alive.all() or not np.isfinite(end).all():
            raise ValueError("Non-finite ray in the public forward model.")
        return end[:, :2] * 1e6

    @staticmethod
    def moments(xy):
        weights = np.array([.25, .1875, .1875, .1875, .1875])
        center = weights @ xy
        radius = np.sqrt(2. * (weights @ np.sum((xy - center)**2, axis=1)))
        return np.array([*center, radius])

    def predict(self, cmd, params, branch=0):
        return self.moments(self._points(cmd, params, branch))

    def energy_correction(self, cmd, params, branch):
        """Estimate the curvature lost by evaluating an energy map at its centre.

        Keep the entrance rays identical across energies. The public transfer
        map uses a linear expansion across an energy interval. Simpson's
        rule recovers the mean of its quadratic curvature term.
        """
        self.apply(cmd, params, branch)
        source = self._bundle()
        span = 20. + 3.*self.scope.source.energy_spread/2.3548
        rays = self.Rays(source.z0, np.tile(source.states, (3, 1)),
                         np.repeat([0., -span, span], 5), np.ones(15), np.zeros((15, 2)))
        q, ok = self.rs.trace(rays, planes=self.plane, apertures=False).at("camera")
        if not ok.all() or not np.isfinite(q).all():
            raise ValueError("Non-finite chromatic transfer.")
        mid, lo, hi = q[:, :2].reshape(3, 5, 2)*1.e6
        return self.moments((lo + 4.*mid + hi)/6.) - self.moments(mid)
