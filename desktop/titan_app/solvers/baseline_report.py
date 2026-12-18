"""Portable viewer for the post-calibration comparison. No column access."""

from base64 import b64encode
import json
from pathlib import Path
from uuid import uuid4


_SUMMARY = ("level", "seed", "acquisitions", "n_frames", "compared", "mean_loss",
            "median_loss", "simulations", "submission_sha256")
_COLUMNS = ("index", "count", "group", "mode", "branch", "sign", "specimen", "loss",
            "reference_counts", "simulation_counts", "centroid_shift_px", "status", "region")


def _encode(item):
    return json.dumps(item, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def _frame(folder, row, secondary):
    frame = {key: row.get(key) for key in _COLUMNS}
    frame[secondary] = row.get(secondary)
    if row.get("preview"):
        relative = Path(row["preview"])
        path = (folder / relative).resolve()
        if relative.anchor or not path.is_relative_to(folder.resolve()) or path.suffix.lower() != ".png":
            raise ValueError("Expected a comparison PNG inside the run directory.")
        data = path.read_bytes()
        if not data.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError(f"Invalid comparison PNG for frame {row['index']}.")
        frame["image"] = "data:image/png;base64," + b64encode(data).decode("ascii")
    elif row["status"] == "ok":
        raise ValueError(f"Missing comparison PNG for frame {row['index']}.")
    return frame


def build(folder, report):
    """Embed each preview once, keeping only one additional image in memory."""
    folder = Path(folder)
    output = folder / "baseline_comparison.html"
    summary = {key: report[key] for key in _SUMMARY}
    if not report["frames"] or len(report["frames"]) != summary["n_frames"]:
        raise ValueError("Inconsistent comparison frame count.")
    if report.get("new_acquisitions", 0) != 0:
        raise ValueError("Free Control verification must use the existing camera images.")
    if report.get("version", 1) == 1:
        # Older PNGs and numbers must keep their original interpretation.
        loss, label, secondary = "legacy loss", "Legacy TV", "total_variation"
        method = ("This archive uses its original Hellinger loss and total variation (TV). "
                  "The saved panels and scores predate the raw count comparison.")
    elif report["version"] == 2 and report.get("metric") == "raw_sse":
        loss, label, secondary = "SSE", "L1 (counts)", "l1_counts"
        method = ("SSE sums the squared pixel count differences in counts². L1 sums their absolute "
                  "values in counts. Both use every native detector pixel at its original location. "
                  "Only the previews combine neighbouring pixels, after taking absolute differences.")
    else:
        raise ValueError("Unknown comparison metric or report version.")
    if report.get("noise_policy", "independent") != "independent":
        raise ValueError("Expected independent simulation noise.")
    page = (_PAGE.replace("__LOSS__", loss).replace("__LABEL__", label)
            .replace("__FIELD__", secondary).replace("__METHOD__", method))
    before, after = page.split("__FRAMES__")
    temp = output.with_suffix(f".{uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf8") as stream:
            stream.write(before.replace("__SUMMARY__", _encode(summary)))
            for i, row in enumerate(report["frames"]):
                if i:
                    stream.write(",\n")
                stream.write(_encode(_frame(folder, row, secondary)))
            stream.write(after)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    return output


_PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Free Control image comparison</title>
<style>
*{box-sizing:border-box}
body{margin:auto;max-width:1232px;padding:22px 24px;background:#f2f6f8;color:#17364b;font:14px/1.4 "Segoe UI",sans-serif;font-variant-numeric:tabular-nums}
header,.line,nav,.controls{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:10px}
h1,h2,p,figure,dl,dd{margin:0}
h1{font-size:26px;letter-spacing:-.7px}h2{font-size:17px}
#run{font-size:12px;text-transform:uppercase;letter-spacing:1.7px;color:#066f67;font-weight:700}
.badge{padding:7px 12px;border:1px solid #b8dfd8;background:#e1f5ee;color:#056459;border-radius:6px;font-weight:650}
section,dl{border:1px solid #d4e0e7;border-radius:11px;background:white;margin-top:14px;padding:14px 15px}
dl{display:grid;grid-template-columns:repeat(5,1fr);padding:12px 0}
dl div{padding:0 18px}dl div+div{border-left:1px solid #dce6eb}
dt,small,footer,.note{font-size:13px;color:#50697a}
dd{font-size:21px;font-weight:650;letter-spacing:-.3px}
dd#coverage,b,.selected{color:#056f67}
button,select{font:inherit;font-weight:600;color:inherit;background:white;border:1px solid #bacdd8;border-radius:6px;padding:6px 10px;cursor:pointer}
button:disabled{opacity:.44;cursor:default}button:hover:enabled,select:hover{background:#ebf8f5;border-color:#78ada8}
#next{background:#096f67;color:white;border-color:#096f67}#next:hover:enabled{background:#085b54}
.controls{justify-content:start;gap:7px}output{text-align:center;min-width:76px;font-weight:600}
input{accent-color:#097368;min-width:60px;flex:1;cursor:pointer}
#selection{margin:14px 0 9px}#metrics{display:flex;gap:16px;flex-wrap:wrap}
figure{border-radius:7px;overflow:hidden}
figcaption{display:grid;grid-template-columns:repeat(3,1fr);text-align:center;background:#17364b;color:#fff;font-weight:600}
figcaption>div{padding:7px 2px;min-width:0}figcaption>div+div{border-left:1px solid #607689}
figcaption small{display:block;font-weight:400;color:#c7dbe4}
#plate,.plate{background:black;position:relative}
#plate::after,.plate::after{content:"";position:absolute;left:33.33333%;top:0;height:100%;width:33.33333%;box-sizing:border-box;border-inline:1px solid #526878;pointer-events:none}
.baseline{display:grid;grid-template-columns:25% 75%;align-items:center;border-bottom:1px solid #bbcbd5}
.baseline>div:first-child{padding:12px 14px}
.baseline p{margin-top:4px;font-size:13px;color:#4a6577}
.baseline h3{font-size:18px;margin:3px 0 10px}
.baselineHead{display:grid;grid-template-columns:repeat(4,1fr);text-align:center;color:white;background:#17364b;font-weight:600;padding:8px 0}
.baselineHead span:first-child{text-align:left;padding-left:14px}
#overview summary{cursor:pointer;font-size:17px;font-weight:650}
#overview summary small{float:right;font-weight:500}
#overview details[open] summary{margin-bottom:12px}
@media(max-width:800px){.baseline{grid-template-columns:1fr}.baselineHead{grid-template-columns:repeat(3,1fr);font-size:12px}
.baselineHead span:first-child{display:none}.baseline p{display:inline-block;margin-right:12px}.baseline h3{margin:0;font-size:16px}}
img{width:100%;height:auto;display:block}
[hidden]{display:none!important}
.note{margin-top:9px}#status{color:#8f4618;font-weight:650;padding:12px;background:#fff5e6}
.scroll{margin-top:10px;overflow:auto;max-height:490px}
table{width:100%;border-collapse:collapse;font-size:13px;text-align:right;white-space:nowrap}
th,td{border-bottom:1px solid #e2ebef;padding:6px 9px}
th{position:sticky;top:0;font-size:12px;background:#eaf1f5;color:#466072}
:is(th,td):nth-child(2),:is(th,td):nth-child(3),:is(th,td):last-child{text-align:left}
tbody tr{cursor:pointer}tbody tr:hover{background:#f2f7fa}
td button{font-size:13px;border:none;background:none;color:#046c64;padding:1px 4px;text-decoration:underline}
.selected,.selected:hover{background:#e1f5f0;font-weight:650}
footer{margin:15px 1px;overflow-wrap:anywhere}footer p+p{margin-top:5px}
@media(max-width:960px){dl div{padding:0 9px}dt{font-size:12px}nav input{order:3;flex-basis:100%}}
@media(max-width:700px){body{padding:12px}h1{font-size:22px}dl{grid-template-columns:repeat(3,1fr);row-gap:10px}
dd{font-size:17px}dl div:nth-child(4){border:0}section{padding:9px}figcaption{font-size:12px}figcaption small{font-size:11px}
#metrics{font-size:12px;gap:7px}select{max-width:100%}.controls{max-width:100%}}
@media print{body{padding:0;background:white}.scroll{max-height:none;overflow:visible}nav{display:none}figure{break-inside:avoid}}
</style></head>
<body>
<header><div><p id="run"></p><h1>Free Control image comparison</h1></div>
<div class="controls"><span>Independent simulation noise</span><div class="badge">0 new acquisitions</div></div></header>
<dl>
<div><dt>Frames compared</dt><dd id="coverage"></dd></div>
<div><dt>Local simulations</dt><dd id="renders"></dd></div>
<div><dt>Mean __LOSS__</dt><dd id="mean"></dd></div>
<div><dt>Median __LOSS__</dt><dd id="median"></dd></div>
<div><dt>Held-out mean __LOSS__</dt><dd id="held"></dd></div>
</dl>
<section id="overview" hidden>
<details open><summary>Baseline images <small id="baselineMean"></small></summary>
<div class="baselineHead"><span>Recorded setting</span><span>Official simulator</span><span>Free Control</span><span>Absolute difference</span></div>
<div id="baselines"></div>
<p class="note">Each row shares one detector window and one log brightness scale. Count change is the simulated total minus the recorded total.</p>
</details>
</section>
<section id="viewer">
<nav aria-label="Frame selection">
<div class="controls">
<select id="group" aria-label="Calibration group"><option value="">All groups</option></select>
<select id="sort" aria-label="Sort order"><option value="count">Acquisition order</option>
<option value="loss">Highest __LOSS__ first</option><option value="centroid_shift_px">Largest shift first</option>
<option value="__FIELD__">Highest __LABEL__ first</option><option value="status">Unavailable first</option></select>
</div>
<input type="range" id="slider" aria-label="Frame in selection" min="1">
<div class="controls"><button id="prev">← Previous</button><output id="position"></output><button id="next">Next →</button></div>
</nav>
<div id="selection" class="line" aria-live="polite"><h2 id="title"></h2>
<div id="metrics"><span>__LOSS__ <b id="loss"></b></span><span>Centroid shift <b id="shift"></b></span><span>__LABEL__ <b id="absolute"></b></span><span>Count change <b id="change"></b></span></div></div>
<p id="status" hidden></p>
<figure id="preview">
<figcaption><div>Recorded image<small id="reference"></small></div><div>Free Control<small id="simulation"></small></div>
<div>Absolute difference<small id="window"></small></div></figcaption>
<div id="plate"><img id="images" alt="Recorded image, simulation and absolute difference" width="1152" height="384"></div>
</figure>
<p class="note">All three panels share the same detector window and log brightness scale. Lower __LOSS__ means a closer match.</p>
</section>
<section>
<div class="line"><h2>Calibration frames</h2><small id="subset"></small></div>
<div class="scroll">
<table><thead><tr><th>Shot</th><th>Group</th><th>Mode</th><th>Sample</th><th>Approach</th><th>Sign</th>
<th>Recorded counts</th><th>Local counts</th><th>Shift (px)</th><th>__LABEL__</th><th>__LOSS__</th><th>Status</th></tr></thead>
<tbody id="rows"></tbody></table>
</div>
<p class="note">Select any row to inspect it. Use ← and → to step through the filtered frames.</p>
</section>
<footer>
<p id="session"></p>
<p>Free Control replays the recorded settings with the final parameters fixed. This check uses no practice answers and makes no changes to the fit.
The held-out mean covers only the frames reserved for validation.</p>
<p>__METHOD__ Centroid shift measures the distance between intensity centres in detector pixels.</p>
<p id="digest"></p></footer>
<script>
const report=__SUMMARY__,frames=[__FRAMES__]
const $=id=>document.getElementById(id), set=(id,value)=>{$(id).textContent=value}
const number=v=>Number.isFinite(v)?v.toLocaleString('en-GB'):'—'
const metric=v=>Number.isFinite(v)?v===0?'0':v.toPrecision(4):'—'
const change=r=>r.status==='ok'?number(r.simulation_counts-r.reference_counts):'-'
const secondary=r=>Number.isInteger(r.__FIELD__)?number(r.__FIELD__):metric(r.__FIELD__)
const mean=rows=>{
 const values=rows.map(r=>r.loss).filter(Number.isFinite)
 return values.length?values.reduce((s,v)=>s+v,0)/values.length:null
}
const labels={sample_in:'Sample in',sample_out:'Sample out',return:'Return to zero',holdout:'Held out',DL_IL:'DL + IL',P1_P2:'P1 + P2',
 beam_deflector_upper:'Beam upper',beam_deflector_lower:'Beam lower',image_deflector_upper:'Image upper',
 image_deflector_lower:'Image lower',c2_aperture:'C2 aperture',c2_refine:'C2 refinement'}
const label=s=>Object.hasOwn(labels,s)?labels[s]:s.replaceAll('_',' ').replace(/^./,c=>c.toUpperCase())
const sign=v=>v>0?'+':v<0?'−':'0'
set('run','Titan 300   /   '+report.level+'   /   Seed '+report.seed)
document.title=$('run').textContent+' · Free Control'
set('coverage',number(report.compared)+' / '+number(report.n_frames))
set('renders',number(report.simulations))
set('mean',metric(report.mean_loss))
set('median',metric(report.median_loss))
set('held',metric(mean(frames.filter(r=>r.group==='holdout'))))
set('session','The official counter remained at '+number(report.acquisitions)+' during this comparison. Summary metrics use all measurable pairs.')
set('digest','Submission SHA-256   '+report.submission_sha256)
const baselines=frames.filter(r=>r.group==='baseline')
$('overview').hidden=!baselines.length
set('baselineMean','Baseline mean __LOSS__  '+metric(mean(baselines)))
for(const r of baselines){
 const row=document.createElement('div'), text=document.createElement('div'), plate=document.createElement('div')
 row.className='baseline'
 function add(tag,value){const el=document.createElement(tag);el.textContent=value;text.append(el)}
 add('b','SHOT '+r.count)
 add('h3',label(r.mode))
 if(r.status==='ok'){
  add('p','__LOSS__  '+metric(r.loss))
  add('p','Centroid shift  '+metric(r.centroid_shift_px)+' px')
  add('p','__LABEL__  '+secondary(r))
  add('p','Recorded  '+number(r.reference_counts)+' counts')
  add('p','Simulated  '+number(r.simulation_counts)+' counts')
  add('p','Count change  '+change(r))
 }else add('p',r.status)
 if(r.image){
  const img=document.createElement('img')
  img.src=r.image
  img.alt=label(r.mode)+' comparison'
  plate.className='plate'
  plate.append(img)
 }
 row.append(text,plate)
 $('baselines').append(row)
}
for(const group of new Set(frames.map(r=>r.group))){
 const size=frames.filter(r=>r.group===group).length
 $('group').add(new Option(label(group)+' ('+size+')',group))
}
let selected=-1, pairs=[]
function show(i){
 if(i<0||i>=pairs.length)return
 const r=pairs[i]
 const table=$('rows').rows
 if(selected>=0)table[selected].classList.remove('selected')
 selected=i
 table[i].classList.add('selected')
 $('prev').disabled=i===0
 $('next').disabled=i===pairs.length-1
 $('slider').value=i+1
 set('position',(i+1)+' / '+pairs.length)
 set('title','Shot '+r.count+'  ·  '+label(r.group)+'  /  '+label(r.mode))
 set('loss',metric(r.loss))
 set('shift',metric(r.centroid_shift_px)+(Number.isFinite(r.centroid_shift_px)?' px':''))
 set('absolute',secondary(r))
 set('change', change(r))
 set('reference',number(r.reference_counts)+' counts')
 set('simulation',number(r.simulation_counts)+' counts')
 const w=r.region?.[2]
 set('window',w?w+' × '+w+' px window':'Shared detector window')
 $('status').hidden=r.status==='ok'
 set('status',r.status)
 $('preview').hidden=!r.image
 if(r.image)$('images').src=r.image
 else $('images').removeAttribute('src')
}
function populate(initial=false){
 const group=$('group').value, order=$('sort').value
 pairs=frames.filter(r=>!group||r.group===group)
 const rank=r=>order==='status'?Number(r.status!=='ok'):(r[order]??-Infinity)
 pairs.sort((a,b)=>(order==='count'?0:rank(b)-rank(a))||a.count-b.count)
 $('slider').max=pairs.length
 set('subset',pairs.length+' frames in view    ·    Mean __LOSS__ '+metric(mean(pairs)))
 $('rows').replaceChildren()
 selected=-1
 for(const [i,r] of pairs.entries()){
  const row=$('rows').insertRow(), button=document.createElement('button')
  button.textContent='#'+r.count
  row.insertCell().append(button)
  for(const value of [label(r.group),label(r.mode),r.specimen?'In':'Out',sign(r.branch),sign(r.sign),
    number(r.reference_counts),number(r.simulation_counts),metric(r.centroid_shift_px),secondary(r),
    metric(r.loss),r.status==='ok'?'OK':r.status]) row.insertCell().textContent=value
  row.onclick=()=>{show(i);$('viewer').scrollIntoView({block:'nearest'})}
 }
 const start=initial?pairs.findIndex(r=>r.group==='baseline'&&r.mode==='sample_in'):0
 show(Math.max(0,start))
}
$('group').onchange=$('sort').onchange=()=>populate()
$('slider').oninput=e=>show(Number(e.target.value)-1)
$('prev').onclick=()=>show(selected-1)
$('next').onclick=()=>show(selected+1)
document.onkeydown=e=>{
 if(['SELECT','INPUT'].includes(e.target.tagName)||e.altKey||e.ctrlKey||e.metaKey)return
 if(e.key==='ArrowLeft'||e.key==='ArrowRight'){e.preventDefault();show(selected+(e.key==='ArrowLeft'?-1:1))}
}
populate(true)
</script></body></html>
"""
