"""Common experiment settings for L2 and L3, using only public commands."""

from dataclasses import dataclass

from .l1_protocol import LENSES, COILS, LOW, UP
from .column_types import Commands

C1, C2, C3, MINI, OL = "c1_lens", "c2_lens", "c3_lens", "mini_condenser", "objective_lens"
GUN, AP = "gun_deflector", "c2_aperture"
BEAM = (UP, LOW)
STEER = BEAM + COILS
DL, IL, P1, P2 = LENSES
OPTICS = (C3, MINI, OL) + LENSES
ALL = (C1, C2) + OPTICS
EXCITATIONS = {
    DL: (.36, .55, .75), IL: (.37, .57, .77),
    P1: (.37, .57, .77), P2: (.71, 1.08, 1.41),
    MINI: (.93, 1.48, 1.93), OL: (.074, .107, .147),
    C3: (.84, 1.19, 1.52, 1.84),
}


@dataclass(frozen=True)
class Exposure:
    group: str
    mode: str
    sign: int
    commands: Commands
    branch: int = 0


class Plan:
    def __init__(self, defaults, branch=0):
        self.defaults, self.branch, self.steps = defaults, branch, []

    def add(self, group, mode, lenses=None, coils=None, *, specimen=False, single=False, branch=None):
        lens = dict.fromkeys(self.defaults.lenses, 0.) | (lenses or {})
        if lens.keys() != self.defaults.lenses.keys() or not (coils or {}).keys() <= self.defaults.deflectors.keys():
            raise ValueError("Unexpected column layout.")
        for s in ((1,) if single else (1, -1)):
            steering = {n: tuple(s * v for v in (coils or {}).get(n, (0., 0.)))
                        for n in self.defaults.deflectors}
            cmd = Commands(lens, steering, specimen, 0., .20, 2)
            direction = (self.branch if branch is None else branch) if any(lens.values()) else 0
            self.steps.append(Exposure(group, mode, s, cmd, direction))

    def base(self):
        self.add("baseline", "sample_in", single=True, specimen=True)
        self.add("baseline", "sample_out", single=True)
        for n in STEER:
            self.add(n, "drift", coils={n: (7., 0.)})
        self.add(GUN, "drift", coils={GUN: (.35, 0.)})

    def isolated(self):
        for lens, settings in EXCITATIONS.items():
            for i, value in enumerate(settings):
                for name, drive in probes(lens, i):
                    self.add(lens, name, {lens: value}, {name: (drive, 0.)})

    def anchors(self):
        # Use a second entrance slope to resolve translations of the optical stack.
        for lens, drive, cond in ((C3, 1.7, 1.24), (C3, 1.7, 1.55),
                                  (OL, .14, .98), (OL, .14, 1.26),
                                  (DL, .68, .84), (DL, .68, 1.12),
                                  (P1, .72, .8), (P2, 1.4, 1.06)):
            self.add("anchor", lens, {C2: cond, lens: drive}, {UP: (1.2, 0.)})

    def check(self):
        self.add("baseline", "return", single=True)
        self.add("holdout", "DL_IL", {DL: .38, IL: .36},
                 {UP: (0., 4.), LOW: (0., -3.), COILS[0]: (0., 1.)})
        self.add("holdout", "P1_P2", {P1: .43, P2: .71},
                 {LOW: (0., 1.), COILS[1]: (0., -2.)})
        self.add("holdout", "Mini_OL", {MINI: 1.3, OL: .095}, {UP: (0., 2.5), LOW: (0., -.9)})
        self.add("holdout", "C3_DL", {C3: .98, DL: .43}, {GUN: (0., .26), LOW: (0., .6)})


def probes(lens, i):
    if lens == C3:
        return [(GUN, .29)] + ([(GUN, .54)] if i in (1, 3) else [])
    if lens in (MINI, OL):
        return [(UP, 5.), (LOW, 6.)]
    # Well separated steering planes give distinct angle/position sensitivity.
    return [(UP, 2.4), (COILS[1], 4.)] + ([(LOW, 2.5), (COILS[0], 3.)] if i == 1 else [])


def l2_plan(defaults, *, anchors=True):
    p = Plan(defaults)
    p.base()
    p.isolated()
    if anchors:
        p.anchors()
    p.check()
    return p.steps
