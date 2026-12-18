"""Build portable review.html pages for completed L1, L2 or L3 experiments."""

import argparse
from base64 import b64encode
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
from struct import pack
from zipfile import BadZipFile
from zlib import compress, crc32

import numpy as np


def validate_archive(archive, sub):
    """Check frame continuity and session totals even for an already-used session."""
    if not isinstance(archive, dict) or not isinstance(sub, dict):
        raise ValueError("Expected JSON objects for experiment and submission.")
    if (archive.get("level") not in ("L1", "L2", "L3") or sub.get("level") != archive["level"]
            or type(archive.get("seed")) is not int or archive["seed"] < 0
            or type(sub.get("seed")) is not int or sub["seed"] != archive["seed"]):
        raise ValueError("Expected a matching level and nonnegative seed.")
    frames, used, limit = archive.get("frames"), sub.get("acquisitions"), archive.get("limit")
    recovered = bool(archive.get("steering_retries"))
    if "retries" in archive:
        # Standalone accounts for discarded partners in a separate ledger.
        # Use the packaged validator so replay, review and export agree.
        if (archive.get("solver") != "standalone" or archive["level"] != "L3"
                or archive.get("version") != 4 or recovered or not frames):
            raise ValueError("Unexpected standalone camera retry log.")
        from titan_app.solvers.standalone_l3 import _runtime
        with _runtime():
            from solver_core.l1_review import validate_archive as validate_standalone
            return validate_standalone(archive, sub)
    if (archive.get("complete") is not True or not isinstance(frames, list) or not frames
            or any(type(archive.get(k)) is not int for k in ("start", "planned", "acquisitions"))
            or type(used) is not int or not 0 <= archive["start"] < used
            or used != archive["acquisitions"] or (not recovered and used - archive["start"] != len(frames))
            or archive["planned"] != len(frames)
            or (limit is not None and (type(limit) is not int or used > limit))):
        raise ValueError("Incomplete experiment or inconsistent acquisition counts.")
    for count, shot in enumerate(frames, archive["start"] + 1):
        if not isinstance(shot, dict) or type(shot.get("count")) is not int or (not recovered and shot["count"] != count):
            raise ValueError(f"Invalid frame sequence at acquisition {count}.")
        for key in ("sign", "branch"):
            value = shot.get(key, 0)
            if type(value) is not int or value not in (-1, 0, 1):
                raise ValueError(f"Invalid {key} at acquisition {count}.")
    if recovered and archive["level"] == "L3":
        from titan_app.imaging.l3_recovery import validate_history
        validate_history(archive)
    elif recovered:
        from titan_app.calibration.calibration_plan import l2_plan
        from titan_app.solvers.l1_protocol import protocol
        from titan_app.solvers.steering_retry import replay_steps
        from titan_app.titan import Commands
        plan = protocol if archive["level"] == "L1" else l2_plan
        replay_steps(plan(Commands(**frames[0]["commands"])), archive)


def _c2_summary(info):
    initial, final = info["initial_z_mm"], info["final_z_mm"]
    change = (final - initial) * 1000
    status = "Accepted" if info["accepted"] else ("Rejected" if info["frames"] else "Skipped")
    unit = "frame" if info["frames"] == 1 else "frames"
    return [
        f"C2 aperture Z · {status} · {info['frames']} {unit}",
        f"Initial {initial:.6f} mm → Final {final:.6f} mm · Change {change:+.2f} µm · {info['reason']}",
    ]


def pupil_summary(archive, diagnostics):
    """Distinguish acquiring the open pupil from accepting its estimate."""
    if archive.get("solver") != "standalone":
        return None
    upstream = diagnostics.get("upstream", {})
    update = upstream.get("aperture_update")
    if update is None:
        return None
    frames = sum(frame["group"] == "open_pupil" for frame in archive["frames"])
    if update["accepted"]:
        reference = upstream["aperture_reference"]
        status = "accepted"
        detail = (f"Independent C2 aperture Z {reference['z_mm']:.6f} mm "
                  f"with standard error {reference['se_um']:.2f} µm. "
                  f"The measurement differs from the initial fit by {update['innovation_um']:+.2f} µm.")
    else:
        status = "rejected"
        detail = update["fallback"]
    return [f"Open-pupil update {status} ({frames} frames)", detail]


def _c2_readout(row):
    if row.get("rejected"):
        return f"Excluded · {row['rejected']}"
    if row["mode"] == "projection":
        return f"Rim radius {row['radius_um']:.2f} µm"
    if row["mode"] == "open":
        return "Open-beam reference"
    name = "Grating transmission" if row["mode"] == "grating" else "Right-half fraction"
    return f"{name} {row['fraction']:.6f}"


def _gray_png(pixels):
    """Embed a grayscale thumbnail in standalone HTML without Qt or a browser fetch."""
    def chunk(tag, data):
        return pack(">I", len(data)) + tag + data + pack(">I", crc32(tag + data))

    height, width = pixels.shape
    header = pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    scanlines = b"".join(b"\0" + row.tobytes() for row in pixels)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
           + chunk(b"IDAT", compress(scanlines)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + b64encode(png).decode("ascii")


def _thumbnail(image):
    """Sum raw detector counts for display only, preserving sparse spots and dose."""
    if (image.dtype != np.uint32 or image.ndim != 2 or image.shape[0] != image.shape[1]
            or not 0 < image.shape[0] <= 4096):
        raise ValueError("Invalid forward comparison image.")
    side = image.shape[0]
    block = next(k for k in (1, 2, 4, 8, 16) if side <= k * 384)
    n = side // block
    reduced = image.reshape(n, block, n, block).sum(axis=(1, 3), dtype=np.float64)
    total = int(reduced.sum())
    return side, total, reduced


def _count_panels(first, second):
    """Render raw counts and pixelwise absolute error with one shared logarithmic scale."""
    if first.shape != second.shape:
        raise ValueError("The two detectors must have the same shape.")
    side, _, reference = _thumbnail(first)
    _, _, simulation = _thumbnail(second)
    n = len(reference)
    block = side // n
    residual = np.empty_like(reference)
    # Compute the difference before pooling. Opposite errors inside one display
    # block must not cancel. Limit the signed temporary to 128 rows at 4K.
    for y in range(0, side, 128):
        delta = np.subtract(first[y:y+128], second[y:y+128], dtype=np.int64)
        np.abs(delta, out=delta)
        residual[y//block:(y+128)//block] = delta.reshape(-1, block, n, block).sum(axis=(1, 3))
    panels = (reference, simulation, residual)
    peak = max(1., *(panel.max() for panel in panels))
    return tuple(np.rint(255 * np.log1p(255 * panel / peak) / np.log(256.)).astype(np.uint8)
                 for panel in panels)


def _paired_rows(info, frames):
    """Show each candidate's own evidence, including early exits and skipped rounds."""
    def shots(indices):
        if len(indices) != 2 or any(type(i) is not int or not 1 <= i <= len(frames) for i in indices):
            raise ValueError("Invalid paired views.")
        return " / ".join(f"#{frames[i - 1]['number']}" for i in indices)

    def change(trial, phase):
        if phase not in trial:
            return "—"
        summary = trial[phase]["combined"]
        return f"{summary['mean']:+.4g} ({summary['n']})"

    trials = {}
    for trial in info["trials"]:
        trials.setdefault(trial["round"], []).append(trial)
    multiscale = info.get("method") == "multiscale"
    rows, levels = [], []
    for step in info["rounds"]:
        number = step["round"]
        seen = set()
        if multiscale:
            for grid in step.get("levels", []):
                level, center, spacing = grid["level"], grid["center"], grid["spacing"]
                if (type(level) is not int or level < 1 or level in seen
                        or not isfinite(center) or not isfinite(spacing) or spacing <= 0
                        or not isinstance(grid["action"], str)):
                    raise ValueError("Invalid multiscale grid.")
                seen.add(level)
                levels.append([number, step["parameter"], level, f"{center:+.5g}",
                               f"{spacing:.5g}", grid["action"]])
        for trial in trials.get(number, [{}]):
            if multiscale and trial and trial["level"] not in seen:
                raise ValueError("Unknown multiscale level.")
            if not trial:
                status = "Skipped"
            elif step["accepted"] and step["delta"] == trial["delta"] and "rejected" not in trial:
                status = "Accepted"
            else:
                status = "Rejected"
            parameter = step["parameter"]
            change_text = f"{trial['delta']:+.4g}" if trial else "-"
            if "width_delta" in trial:
                parameter += " + half_width_mm"
                change_text += f" / {trial['width_delta']:+.4g}"
            first_level = [trial.get("level", "—")] if multiscale else []
            rows.append([number, parameter, *first_level, change_text,
                         shots(step["fit_indices"]),
                         shots(step["validation_indices"]) if "check" in trial else "—",
                         *(change(trial, phase) for phase in ("screen", "repeat", "check", "display")),
                         f"{status}. {trial.get('rejected', step['reason'])}"])
    return rows, levels


def _forward_match(folder, frames=()):
    """Show only the optional matched image pair bound to this exact submission."""
    report, pair = folder / "forward_match.json", folder / "forward_pair.npz"
    if not report.is_file() or not pair.is_file():
        return None
    try:
        info = json.loads(report.read_bytes())
        if (not isinstance(info, dict) or info.get("version") not in (1, 2)
                or (info["version"] == 2 and (info.get("metric") != "raw_sse"
                                              or info.get("noise_policy", "independent") != "independent"))
                or info["submission_sha256"] != sha256((folder / "submission.json").read_bytes()).hexdigest()
                or info["pair_sha256"] != sha256(pair.read_bytes()).hexdigest()):
            return None
        if any(type(info[key]) is not int or info[key] < 0
               for key in ("accepted", "attempted", "reference_count", "simulations")):
            return None
        if info["accepted"] > info["attempted"] or not isinstance(info["reason"], str):
            return None
        raw_sse = info["version"] == 2
        label = "Raw SSE" if raw_sse else "Image loss"
        before, after = info["loss_before"], info["loss_after"]
        if before is None and after is None:
            loss = f"{label} unavailable"
        elif all(isinstance(v, (float, int)) and isfinite(v) and v >= 0 for v in (before, after)):
            loss = f"{label} {before:.5g} → {after:.5g}"
        else:
            return None
        from titan_app.free_preview import comparison_region
        with np.load(pair, allow_pickle=False) as data:
            first, second = data["reference"], data["simulation"]
        y, x, width = comparison_region(first, second)
        region = np.s_[y:y+width, x:x+width]
        panels = _count_panels(first[region], second[region])
        ref_counts, sim_counts = int(first.sum()), int(second.sum())
    except (BadZipFile, EOFError, KeyError, TypeError, ValueError, OSError):
        # An interrupted or obsolete optional export must not hide the scan.
        return None
    if raw_sse:
        metric = "SSE sums squared raw count differences over all detector pixels (counts²)."
        metric += " Simulation noise is independent."
    else:
        metric = "This archived fit used multiscale Hellinger loss for normalized count distributions."
    paired, levels = [], []
    if raw_sse and info.get("method") in ("paired", "multiscale") and frames:
        try:
            paired, levels = _paired_rows(info, frames)
        except (KeyError, TypeError, ValueError):
            # A damaged optional trace must not suppress the verified image pair.
            pass
    return dict(loss=loss, reason=info["reason"], metric_note=metric, raw_sse=raw_sse, paired=paired,
                method=info.get("method"), levels=levels,
                fit_indices=info.get("fit_indices", []), validation_indices=info.get("validation_indices", []),
                losses_before=info.get("losses_before"), losses_after=info.get("losses_after"),
                objective_before=info.get("objective_before"), objective_after=info.get("objective_after"),
                summary=(f"{info['simulations']:,} local simulations · {width} × {width} px view · "
                         f"{info['accepted']} of {info['attempted']} proposals accepted"),
                titles=[f"Reference #{info['reference_count']} · {ref_counts:,} counts",
                        f"Free Control · {sim_counts:,} counts", "Absolute difference"],
                images=[_gray_png(panel) for panel in panels])


def _comparison_summary(folder):
    """Link a full-series report only when both of its inputs still match."""
    path = folder / "baseline_comparison.json"
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_bytes())
        for file, key in (("submission.json", "submission_sha256"), ("experiment.json", "experiment_sha256"),
                          ("baseline_comparison.html", "html_sha256")):
            if sha256((folder / file).read_bytes()).hexdigest() != report[key]:
                return None
        label = f"Compare all images in Free Control ({report['compared']} / {report['n_frames']})"
        if report.get("metric") == "raw_sse":
            if report.get("mean_loss") is not None:
                label += f" · Mean SSE {report['mean_loss']:.5g} counts²"
            if report.get("mean_l1_counts") is not None:
                label += f" · Mean L1 {report['mean_l1_counts']:,.1f} counts"
        return label
    except (OSError, ValueError, KeyError, TypeError):
        return None


def load_run(folder):
    def read(name):
        return json.loads((folder / name).read_text(encoding="utf8"))

    exp, diag, sub = read("experiment.json"), read("diagnostics.json"), read("submission.json")
    validate_archive(exp, sub)
    frames = []
    for shot, measured in zip(exp["frames"], diag["frames"], strict=True):
        name = shot["file"]
        path = (folder / name).resolve()
        if path.parent != folder.resolve() or path.suffix != ".npz":
            raise ValueError("Invalid frame path.")
        if sha256(path.read_bytes()).hexdigest() != shot["sha256"]:
            raise ValueError(f"Frame checksum mismatch in {name}.")
        with np.load(path, allow_pickle=False) as data:
            image, origin, shape = data["image"], data["origin"], data["shape"]
        if (image.ndim != 2 or image.dtype != np.uint32 or origin.shape != (2,) or shape.shape != (2,)
                or np.any(origin < 0) or np.any(shape <= 0) or np.any(origin + image.shape > shape)):
            raise ValueError(f"Invalid detector counts or crop bounds for {name}.")
        if (measured["index"] != len(frames) + 1 or int(image.sum()) != measured["counts"]
                or shot.get("branch", 0) != measured.get("branch", shot.get("branch", 0))
                or any(shot[k] != measured[k] for k in ("group", "mode", "sign"))):
            raise ValueError(f"Frame and diagnostics disagree for {name}.")
        # Keep exact counts and offsets for pixel inspection, even in a sparse diffraction image.
        indices = np.flatnonzero(image)
        frames.append(dict(number=shot["count"], commands=shot["commands"], pitch=shot["pixel_size_m"] * 1e6,
                           branch=shot.get("branch", 0), current=shot.get("beam_current_A"),
                           shape=shape.tolist(), origin=origin.tolist(), crop=image.shape,
                           index=indices.tolist(), counts=image.flat[indices].tolist(),
                           **{k: measured[k] for k in ("group", "mode", "sign", "x_um", "y_um")},
                           total=measured["counts"]))
        if shot["group"] == "c2_refine":
            frames[-1]["measurement"] = _c2_readout(measured)
    estimates = [[name, key, val, sigma, sub["identifiability"][f"{name}.{key}"]]
                 for name, fields in sub["estimates"].items() for key, (val, sigma) in fields.items()]
    tests = [[pair["mode"], pair["nominal_residual_um"], pair["residual_um"]]
             for pair in diag["comparisons"] if pair["group"] == "holdout"]
    data = dict(level=exp["level"], seed=exp["seed"], frames=frames, start=exp["start"],
                acquisitions=exp["acquisitions"], estimates=estimates, tests=tests)
    if exp.get("steering_retries"):
        events = exp["steering_retries"]
        skipped = sum(event["skipped"] for event in events)
        data["recovery"] = f"Retries {len(events) - skipped}   /   Skipped groups {skipped}"
    elif exp.get("retries"):
        events = exp["retries"]
        discarded = sum(event["after"] - event["before"] for event in events)
        data["recovery"] = f"Retries {len(events)}   /   Discarded paid images {discarded}"
    if "c2_refinement" in diag:
        data["c2_summary"] = _c2_summary(diag["c2_refinement"])
    elif summary := pupil_summary(exp, diag):
        data["c2_summary"] = summary
    match = _forward_match(folder, frames)
    if match is not None:
        data["forward_match"] = match
    comparison = _comparison_summary(folder)
    if comparison:
        data["comparison"] = comparison
    # A folder may have been refitted since the previous export.
    stem = f"{sub['level']}_{sub['seed']}"
    out, graphic = folder / f"{stem}.json", folder / f"{stem}_histogram.png"
    if out.is_file() and graphic.is_file():
        try:
            payload = out.read_bytes()
            entry = json.loads(payload)
            with graphic.open("rb") as stream:
                tag = b"SubmissionSHA256\x00" + sha256(payload).hexdigest().encode("ascii")
                if (entry["estimates"] == sub["estimates"] and entry["images"] == sub["acquisitions"]
                        and entry["level"] == sub["level"] and entry["seed"] == sub["seed"]
                        and tag in stream.read(4096)):
                    data["exports"] = dict(json=out.name, png=graphic.name,
                                           content=b64encode(payload).decode("ascii"),
                                           image="data:image/png;base64," + b64encode(graphic.read_bytes()).decode("ascii"))
        except (OSError, ValueError, TypeError, KeyError):
            pass
    return data


PAGE = r"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Titan 300 · Column calibration</title>
<style>
*{box-sizing:border-box}body{margin:auto;padding:22px;max-width:1320px;font:14px/1.45 "Segoe UI",sans-serif;color:#17364b;background:#f1f5f8;font-variant-numeric:tabular-nums}
header,nav,.row{display:flex;align-items:center;gap:12px}header,.row{justify-content:space-between}
h1,h2,p{margin:0}h1{font-size:24px;letter-spacing:-.6px}h2{font-size:16px}p,small{color:#526e80;font-size:13px}
b{color:#086e65}nav,section{padding:15px;background:white;border:1px solid #d6e2e9;border-radius:12px}
nav{margin:16px 0}button,select{font:inherit;font-weight:600;color:inherit;padding:7px 11px;background:white;border:1px solid #bbcbd5;border-radius:6px}
button:hover:enabled{background:#e4f4f1;cursor:pointer}button:disabled{opacity:.45}#next{background:#096e65;color:white}
input{min-width:50px;flex:1;accent-color:#08766e;cursor:pointer}output{font-weight:650}
main{display:grid;grid-template-columns:1fr 1fr .84fr;gap:14px}section{min-width:0}
canvas{display:block;width:100%;aspect-ratio:1;background:#091922;border-radius:6px;margin:10px 0;cursor:crosshair}
table{width:100%;border-collapse:collapse;text-align:right}th,td{padding:5px 10px;border-bottom:1px solid #e4edf2}th{font-size:12px;color:#526e80;background:#edf3f6}
:is(th,td):first-child{text-align:left}aside table{font-size:13px}aside :is(th,td){padding:3px 7px}
aside h2{margin-bottom:8px}aside table+table{margin-top:10px}aside p{margin-top:8px}
.active{color:#086e65;font-weight:650;background:#f0faf7}
#info{margin:10px 0 0;display:flex;gap:18px;flex-wrap:wrap}#info span{white-space:nowrap}
.lower{margin-top:14px;overflow:auto}.lower table{margin-top:10px}.lower tr:hover{background:#f4f9fa}
#matchViews{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin:10px 0}
#matchViews figure{margin:0;font-weight:600}#matchViews img{display:block;width:100%;max-width:384px;border-radius:6px;margin:6px auto}
#matchViews figcaption{text-align:center}#match .row{flex-wrap:wrap}
#paired table{font-size:13px}#paired :is(th,td){padding:6px;white-space:nowrap}
#paired :is(th,td):nth-child(2),#paired :is(th,td):last-child{text-align:left}
#paired :is(th,td):last-child{white-space:normal;min-width:180px}
#gridLevels{margin-bottom:16px}
@media(max-width:620px){#matchViews{grid-template-columns:1fr}}
#status{font-size:15px;font-weight:600}#readout{min-height:20px;margin-top:6px}
@media(max-width:980px){main{grid-template-columns:1fr 1fr}aside{grid-column:1/-1}nav,header{flex-wrap:wrap}input{flex-basis:100%}}
@media(max-width:620px){body{padding:10px}main{display:block}section{margin:10px 0}table{white-space:nowrap}}
</style>
<header><div><p id="seed"></p><h1 id="title">Column calibration</h1><p id="summary"></p></div>
<div><div id="status"></div><p>Use ← / → to step through the series.</p></div></header>
<section class="lower" id="exports" hidden>
<div class="row"><h2>Calibration results</h2><a id="contest" download></a></div>
<a id="histLink"><img id="histogram" alt="Calibration histogram" style="display:block;width:100%;height:auto"></a>
</section>
<section class="lower" id="comparison" hidden><a href="baseline_comparison.html" id="compareLink"></a></section>
<section class="lower" id="match" hidden>
<div class="row"><h2>Free Control match</h2><b id="matchLoss"></b></div>
<p id="matchSummary"></p><div id="matchViews"></div>
<p>All three views use one detector window and one logarithmic scale for raw counts.
Absolute differences are calculated at detector resolution before summing pixels for display.
<span id="metricNote"></span></p>
<table id="fitLosses" hidden></table><p id="confirmViews"></p>
</section>
<section class="lower" id="paired" hidden>
<div id="gridTrace" hidden>
<h2>Multiscale five-point search</h2>
<p>Each round varies one parameter. Center and offset are shifts from its value at the start of the round.
Spacing is the distance between adjacent points. First level marks the first evaluation of each candidate.</p>
<table id="gridLevels"></table>
</div>
<h2 id="trialTitle">Paired refinement decisions</h2>
<p>Shots are listed in order of increasing then decreasing lens excitation. Screen and repeat use the fit pair. Check uses a different excitation.</p>
<p>ΔSSE is the mean change in raw SSE from the fit at the start of the round, summed over both shots for each scan pair. Negative values improve the match.
Parentheses give the number of paired draws. A dash means no result.</p>
<table id="pairedTrials"></table>
</section>
<section class="lower" id="c2" hidden><h2 id="c2Status"></h2><p id="c2Result"></p></section>
<nav><button id="prev">← Previous</button><output id="position"></output><button id="next">Next →</button>
<input id="slider" type="range" min="1" step="1" aria-label="Frame number"><select id="jump" aria-label="Jump to group"></select></nav>
<main>
<section><div class="row"><h2>Full detector</h2><small id="size"></small></div>
<canvas id="full" width="900" height="900"></canvas><p id="field"></p><p>Dashed lines mark the optical axis. The amber ring marks the centroid.</p></section>
<section><div class="row"><h2>Beam detail</h2><small id="zoom"></small></div>
<canvas id="detail" width="900" height="900"></canvas><p id="span"></p><p>Log intensity, scaled to the brightest pixel in this frame.</p></section>
<aside><section><h2>Applied commands</h2><table id="lenses"></table><table id="coils"></table><p id="settings"></p></section></aside>
</main>
<section id="info"></section><p id="readout"></p>
<section class="lower" id="holdouts"><h2>Held-out response error</h2><p>Distance between the predicted and measured response for each validation setting.</p><table id="tests"></table></section>
<section class="lower"><h2>Estimated column parameters</h2><p>Uncertainties and identifiability are from the submitted fit.</p><table id="estimates"></table></section>
<script>
const data=__PAYLOAD__, frames=data.frames, $=id=>document.getElementById(id)
const names={c1_lens:'C1',c2_lens:'C2',c3_lens:'C3',mini_condenser:'Mini condenser',objective_lens:'Objective',diffraction_lens:'Diffraction lens',
intermediate_lens:'Intermediate lens',projector_lens_1:'Projector 1',projector_lens_2:'Projector 2',gun_deflector:'Gun',beam_deflector_upper:'Beam upper',
beam_deflector_lower:'Beam lower',image_deflector_upper:'Image upper',image_deflector_lower:'Image lower',baseline:'Baseline',holdout:'Held out',DL_IL:'DL + IL',P1_P2:'P1 + P2'}
names.c2_aperture='C2 aperture'
names.c2_refine='C2 refinement'
names.open_pupil='Open pupil'
const labels={z_mm:['Axial position','mm'],half_width_mm:['Half-width','mm'],gain:['Lens gain','×'],gain_mT_per_unit:['Deflector gain','mT/unit'],rotation_deg:['Rotation','°'],hysteresis:['Hysteresis','fraction']}
const label=k=>names[k]||k.replaceAll('_',' '), num=x=>Number(x.toPrecision(9)).toString()
function table(id,head,rows,active=false){
 const t=$(id);t.replaceChildren()
 for(const [i,row] of [head,...rows].entries()){
  const tr=t.insertRow()
  if(active&&i&&row.slice(1).some(Number))tr.className='active'
  for(const text of row){const cell=document.createElement(i?'td':'th');cell.textContent=text;tr.append(cell)}
 }
}
function plot(id,f,source,x0,y0,side){
 const canvas=$(id),ctx=canvas.getContext('2d'),n=canvas.width,k=n/side
 const [h,w]=f.shape,[r,c]=f.origin
 ctx.fillStyle='#091922';ctx.fillRect(0,0,n,n)
 ctx.imageSmoothingEnabled=k<1
 ctx.drawImage(source,(c-x0)*k,(r-y0)*k,source.width*k,source.height*k)
 if(id==='full'){
  ctx.strokeStyle='#5d8292';ctx.lineWidth=1.5;ctx.setLineDash([6,9]);ctx.beginPath()
  ctx.moveTo(n/2,0);ctx.lineTo(n/2,n);ctx.moveTo(0,n/2);ctx.lineTo(n,n/2);ctx.stroke()
  ctx.setLineDash([]);ctx.strokeStyle='#ffc86e';ctx.lineWidth=3;ctx.beginPath()
  if(f.total&&Number.isFinite(f.x_um)&&Number.isFinite(f.y_um)){
   ctx.arc((w/2+f.x_um/f.pitch)*k,(h/2-f.y_um/f.pitch)*k,15,0,2*Math.PI);ctx.stroke()
  }
 }
 canvas.onmousemove=e=>{
  const box=canvas.getBoundingClientRect(),x=Math.floor(x0+(e.clientX-box.left)*side/box.width),y=Math.floor(y0+(e.clientY-box.top)*side/box.height)
  const i=(x<c||x>=c+source.width)?-1:f.index.indexOf((y-r)*source.width+x-c)
  $('readout').textContent='Column '+x+'   /   Row '+y+'   /   '+(f.counts[i]||0).toLocaleString('en-US')+' counts   /   X '+((x+.5-w/2)*f.pitch).toFixed(2)+' µm   /   Y '+((h/2-y-.5)*f.pitch).toFixed(2)+' µm'
 }
 canvas.onmouseleave=hint
}
function hint(){$('readout').textContent='Hover for raw counts. Coordinates start at the detector center, with +X right and +Y up.'}
let index=0
function show(i){
 index=Math.max(0,Math.min(frames.length-1,i))
 const f=frames[index],c=f.commands,[h,w]=f.shape,[r,col]=f.origin,[ch,cw]=f.crop
 $('slider').value=index+1;$('position').textContent=(index+1)+' / '+frames.length
 $('prev').disabled=!index;$('next').disabled=index===frames.length-1
 for(const o of $('jump').options)if(+o.value<=index)o.selected=true
 const sign=!f.sign||f.group==='c2_refine'||['sample_in','sample_out','return'].includes(f.mode)?'':f.sign>0?' (+)':' (-)'
 const branch=f.branch>0?'   /   ↑ From below':f.branch<0?'   /   ↓ From above':''
 $('status').textContent='Shot '+f.number+'   /   '+label(f.group)+'   /   '+label(f.mode)+sign+branch
 const source=document.createElement('canvas');source.width=cw||1;source.height=ch||1
 const ctx=source.getContext('2d'),img=ctx.createImageData(source.width,source.height),peak=Math.log1p(f.counts.reduce((a,b)=>Math.max(a,b),1))
 f.index.forEach((p,j)=>{const v=Math.round(255*Math.log1p(f.counts[j])/peak);img.data.set([v,v,v,255],p*4)})
 ctx.putImageData(img,0,0)
 const side=Math.min(w,Math.max(12,Math.ceil(Math.max(cw,ch)*1.24)))
 const start=(x,d)=>Math.max(0,Math.min(w-side,Math.floor(x+(d-side)/2)))
 plot('full',f,source,0,0,w);plot('detail',f,source,start(col,cw),start(r,ch),side)
 $('size').textContent=w+' × '+h+' px';$('zoom').textContent=(w/side).toFixed(1)+'× view'
 $('field').textContent=(w*f.pitch/1000).toFixed(3)+' mm wide   /   '+num(f.pitch)+' µm per pixel'
 $('span').textContent=side+' × '+side+' px   /   '+(side*f.pitch/1000).toFixed(3)+' mm wide'
 table('lenses',['Lens','Excitation'],Object.entries(c.lenses).map(([n,v])=>[label(n),num(v)]),true)
 table('coils',['Deflector','X','Y'],Object.entries(c.deflectors).map(([n,v])=>[label(n),...v.map(num)]),true)
 $('settings').textContent='Specimen '+(c.specimen?'in':'out')+'   /   HT offset '+num(c.ht_volts)+' V   /   '+num(c.exposure_ms)+' ms   /   Bin '+c.binning
 $('info').replaceChildren()
 const split=f.group==='c2_refine'&&f.mode==='split'
 const centroid=split?'Intensity-weighted pixel centroid':'Centroid'
 const coord=v=>split?(v/f.pitch).toFixed(4)+' px':v.toFixed(3)+' µm'
 const details=f.total&&Number.isFinite(f.x_um)&&Number.isFinite(f.y_um)?
   [centroid,'X   '+coord(f.x_um),'Y   '+coord(f.y_um)]:['Centroid unavailable']
 if(f.measurement)details.push(f.measurement)
 details.push(f.total.toLocaleString('en-US')+' counts')
 if(Number.isFinite(f.current))details.push('Beam current   '+num(f.current*1e9)+' nA')
 for(const text of details){
  const item=document.createElement(text===centroid?'b':'span');item.textContent=text;$('info').append(item)
 }
 hint()
}
$('seed').textContent='TITAN 300   /   BM-CETA   /   '+data.level+'   /   SEED '+data.seed
document.title='Titan 300 · '+data.level+' · Seed '+data.seed
$('title').textContent=({L1:'Projection system calibration',L2:'Illumination and projection calibration',L3:'Full column and lens hysteresis'})[data.level]
$('summary').textContent=frames.length+' frames in this run   /   '+data.acquisitions+' session acquisitions   /   '+data.estimates.length+' fitted parameters'
if(data.recovery)$('summary').textContent+='   /   '+data.recovery
if(data.exports){
  $('contest').textContent='Competition JSON · '+data.exports.json
  $('contest').download=data.exports.json
  $('contest').href='data:application/json;base64,'+data.exports.content
  $('histLink').download=data.exports.png
  $('histLink').href=$('histogram').src=data.exports.image
  $('exports').hidden=false
}
if(data.comparison){
 $('compareLink').textContent=data.comparison
 $('comparison').hidden=false
}
if(data.forward_match){
 const match=data.forward_match
 $('matchLoss').textContent=match.loss
 $('metricNote').textContent=match.metric_note
 if(match.paired.length){
  const multi=match.method==='multiscale'
  if(multi){
   $('trialTitle').textContent='Multiscale refinement decisions'
   if(match.levels.length){
    table('gridLevels',['Round','Parameter','Level','Center','Spacing','Action'],match.levels)
    $('gridTrace').hidden=false
   }
  }
  const step=multi?['First level','Offset']:['Step']
  table('pairedTrials',['Round','Parameter',...step,'Fit shots','Check shots','Screen ΔSSE','Repeat ΔSSE','Check ΔSSE','Load ΔSSE','Decision'],match.paired)
  match.paired.forEach((row,i)=>{if(row[row.length-1].startsWith('Accepted'))$('pairedTrials').rows[i+1].className='active'})
  $('paired').hidden=false
 }
 if(match.losses_before&&match.losses_after){
  const setting=i=>{const f=frames[i-1];return 'Shot '+f.number+' / '+label(f.group)+' / '+label(f.mode)}
  const views=['Displayed reference',...match.fit_indices.map(setting)]
  const rows=views.map((s,i)=>[s,match.losses_before[i].toPrecision(5),match.losses_after[i].toPrecision(5)])
  rows.push([match.raw_sse?'Joint SSE':'Weighted joint RMS',match.objective_before.toPrecision(5),match.objective_after.toPrecision(5)])
  const metric=match.raw_sse?'SSE (counts²)':'loss'
  table('fitLosses',['Matched view','Initial '+metric,'Final '+metric],rows)
  $('fitLosses').hidden=false
  $('confirmViews').textContent='Reserved for confirmation · '+match.validation_indices.map(setting).join(' · ')
 }
 $('matchSummary').textContent=match.summary+' · '+match.reason
 match.images.forEach((uri,i)=>{
  const figure=document.createElement('figure'),img=document.createElement('img'),caption=document.createElement('figcaption')
  img.src=uri;img.alt=caption.textContent=match.titles[i]
  figure.append(caption,img);$('matchViews').append(figure)
 })
 $('holdouts').querySelector('p').textContent='These response errors describe the initial fit before the Free Control refinement.'
 $('match').hidden=false
}
if(data.c2_summary){
 $('c2Status').textContent=data.c2_summary[0]
 $('c2Result').textContent=data.c2_summary[1]
 $('c2').hidden=false
}
$('prev').onclick=()=>show(index-1);$('next').onclick=()=>show(index+1)
$('slider').max=frames.length;$('slider').oninput=e=>show(+e.target.value-1)
frames.forEach((f,i)=>{if(i===0||frames[i-1].group!==f.group)$('jump').add(new Option((i+1)+'   '+label(f.group),i))})
$('jump').onchange=e=>{show(+e.target.value);e.target.blur()}
document.onkeydown=e=>{
 if(e.target.tagName==='SELECT'||e.altKey||e.ctrlKey||e.metaKey)return
 const dest={ArrowLeft:index-1,ArrowRight:index+1,Home:0,End:frames.length-1}[e.key]
 if(dest!==undefined){e.preventDefault();show(dest)}
}
$('holdouts').hidden=!data.tests.length
table('tests',['Setting','Nominal (µm)','Fitted (µm)'],data.tests.map(([m,a,b])=>[label(m),a.toFixed(4),b.toFixed(4)]))
table('estimates',['Component','Parameter','Unit','Estimate','1σ','Identifiability'],data.estimates.map(([n,k,v,s,q])=>[label(n),...labels[k],num(v),num(s),q]))
show(0)
</script></html>
"""


def build(folder):
    folder = Path(folder)
    payload = json.dumps(load_run(folder), separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")
    output = folder / "review.html"
    output.write_text(PAGE.replace("__PAYLOAD__", payload), encoding="utf8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    for directory in parser.parse_args().runs:
        print(build(directory))
