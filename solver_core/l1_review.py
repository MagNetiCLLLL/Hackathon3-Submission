"""Build portable review.html pages for completed L1, L2 or L3 experiments."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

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
    retries = archive.get("retries", [])
    if not isinstance(retries, list) or (retries and archive["level"] != "L3"):
        raise ValueError("Invalid camera retry history.")
    if (archive.get("complete") is not True or not isinstance(frames, list)
            or any(type(archive.get(k)) is not int for k in ("start", "planned", "acquisitions"))
            or type(used) is not int or not 0 <= archive["start"] < used
            or used != archive["acquisitions"]
            or archive["planned"] != len(frames)
            or (limit is not None and (type(limit) is not int or used > limit))):
        raise ValueError("Incomplete experiment or inconsistent acquisition counts.")
    count, pos = archive["start"], 0
    for i, shot in enumerate(frames, 1):
        while pos < len(retries):
            event = retries[pos]
            if not isinstance(event, dict):
                raise ValueError("Invalid camera retry record.")
            if event.get("first") != i:
                break
            failed, after = event.get("failed"), event.get("after")
            if (type(failed) is not int or failed not in (0, 1) or i+failed > len(frames)
                    or event.get("before") != count or type(after) is not int
                    or after-count not in (failed, failed+1)):
                raise ValueError("Inconsistent camera retry counter.")
            pos += 1
            count = after
        count += 1
        if not isinstance(shot, dict) or type(shot.get("count")) is not int or shot["count"] != count:
            raise ValueError(f"Invalid frame sequence at acquisition {count}.")
        for key in ("sign", "branch"):
            value = shot.get(key, 0)
            if type(value) is not int or value not in (-1, 0, 1):
                raise ValueError(f"Invalid {key} at acquisition {count}.")
    if count != used or pos != len(retries) or count-archive["start"]-len(frames) > 8:
        raise ValueError("Inconsistent camera retry totals.")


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
    estimates = [[name, key, val, sigma, sub["identifiability"][f"{name}.{key}"]]
                 for name, fields in sub["estimates"].items() for key, (val, sigma) in fields.items()]
    tests = [[pair["mode"], pair["nominal_residual_um"], pair["residual_um"]]
             for pair in diag["comparisons"] if pair["group"] == "holdout"]
    return dict(level=exp["level"], seed=exp["seed"], frames=frames, start=exp["start"],
                acquisitions=exp["acquisitions"], estimates=estimates, tests=tests)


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
#status{font-size:15px;font-weight:600}#readout{min-height:20px;margin-top:6px}
@media(max-width:980px){main{grid-template-columns:1fr 1fr}aside{grid-column:1/-1}nav,header{flex-wrap:wrap}input{flex-basis:100%}}
@media(max-width:620px){body{padding:10px}main{display:block}section{margin:10px 0}table{white-space:nowrap}}
</style>
<header><div><p id="seed"></p><h1 id="title">Column calibration</h1><p id="summary"></p></div>
<div><div id="status"></div><p>Use ← / → to step through the series.</p></div></header>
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
 const sign=!f.sign||['sample_in','sample_out','return'].includes(f.mode)?'':f.sign>0?' (+)':' (−)'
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
 const details=f.total&&Number.isFinite(f.x_um)&&Number.isFinite(f.y_um)?
   ['Centroid','X   '+f.x_um.toFixed(3)+' µm','Y   '+f.y_um.toFixed(3)+' µm']:['Centroid unavailable']
 details.push(f.total.toLocaleString('en-US')+' counts')
 if(Number.isFinite(f.current))details.push('Beam current   '+num(f.current*1e9)+' nA')
 for(const text of details){
  const item=document.createElement(text==='Centroid'?'b':'span');item.textContent=text;$('info').append(item)
 }
 hint()
}
$('seed').textContent='TITAN 300   /   BM-CETA   /   '+data.level+'   /   SEED '+data.seed
document.title='Titan 300 · '+data.level+' · Seed '+data.seed
$('title').textContent=({L1:'Projection system calibration',L2:'Illumination and projection calibration',L3:'Full column and lens hysteresis'})[data.level]
$('summary').textContent=frames.length+' frames in this run   /   '+data.acquisitions+' session acquisitions   /   '+data.estimates.length+' fitted parameters'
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
