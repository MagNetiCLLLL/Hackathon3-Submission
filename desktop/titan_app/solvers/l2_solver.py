"""L2 static 33-parameter column calibration."""

from titan_app.calibration.calibration_fit import solve
from titan_app.calibration.calibration_measure import read_archive
from titan_app.calibration.calibration_plan import l2_plan


def fit(folder, team="Titan calibration", *, progress=None, stop=None, db=None):
    archive = read_archive(folder, "L2", l2_plan)
    return solve(folder, archive, team, progress, stop, db)
