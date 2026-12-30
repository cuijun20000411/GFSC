"""Self-contained comparison of two co-registered, unsmoothed fields."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

POLLUTANTS={"no2":"NO₂","o3":"O₃","pm25":"PM₂.₅"}


def write_viewer(path, gfsc, idw, stations, time_idx, power=None, *, pollutant="no2",
                 smoke=False, table, summary):
    """Write an offline HTML viewer."""
    if pollutant not in POLLUTANTS:
        raise ValueError("Unsupported pollutant")
    stations, hours = np.asarray(stations), np.asarray(time_idx)
    if (hours.ndim != 1 or hours.size == 0 or hours.dtype.kind not in "iu"
            or np.any(hours[1:] <= hours[:-1]) or hours.min() < 0):
        raise ValueError("Expected sorted, distinct original hour indices")
    if (stations.shape != (55, 2) or stations.dtype.kind not in "iu"
            or np.any(stations < 0) or np.any(stations >= (27, 37))
            or len(np.unique(stations, axis=0)) != 55):
        raise ValueError("Expected 55 distinct, valid (row, col) positions")
    fields = np.stack((gfsc, idw)).astype("<f8", copy=False)
    if fields.shape != (2, hours.size, 27, 37) or not np.isfinite(fields).all():
        raise ValueError("Expected two finite arrays, each shaped (hours, 27, 37)")
    if power is not None and not 0 < float(power) < np.inf:
        raise ValueError("Invalid IDW power")
    # A numeric payload plus a base64 field preserves the raw values without
    # pulling external scripts or reading other files through file:// URLs.
    keys = ["station_max", "station_median", "n_max_stations", "zoom_row", "zoom_col",
            "gfsc_neighbor_mean", "idw_neighbor_mean", "gfsc_drop", "idw_drop",
            "n_radial_pairs", "gfsc_radial_r2", "idw_radial_r2"]
    if not np.array_equal(np.asarray(table.time_idx), hours):
        raise ValueError("Diagnostic hours differ from the fields")
    data = dict(hours=hours.tolist(), sites=stations.tolist(), smoke=bool(smoke),
                diagnostic=json.loads(table[keys].to_json(orient="records")),
                typical=summary["typical_test_hour"]-1, peak=summary["peak_test_hour"]-1,
                power=None if power is None else float(power),
                fields=base64.b64encode(fields.tobytes()).decode("ascii"))
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    page = _HTML.replace("__PAYLOAD__", json.dumps(data, allow_nan=False, separators=(",", ":")))
    page = page.replace("__POL__", POLLUTANTS[pollutant]).replace("__FILE__", pollutant.upper())
    note = '<p style="color:#a32b23;font-weight:700">Smoke test only. The scores and maps are for checking the workflow.</p>' if smoke else ""
    output.write_text(page.replace("__NOTE__", note), encoding="utf-8")


_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>__POL__ full-network maps · GFSC</title>
<style>
*{box-sizing:border-box}
:root{--fg:#14334a;--slate:#536c7b;--a:#006e67;--line:#d4e1e4;--bg:#f3f7f7}
body{margin:0;color:var(--fg);background:var(--bg);font:15px/1.55 system-ui,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1200px;margin:auto;padding:22px 22px 30px}
header,nav,.controls,.time,.stats,figcaption{display:flex;align-items:center;flex-wrap:wrap;gap:10px}
header,nav,figcaption{justify-content:space-between}
h1,h2,p,figure{margin:0}h1{font-size:clamp(22px,3vw,31px);line-height:1.3}h2{font-size:18px}
small,.note{font-size:14px;color:var(--slate);overflow-wrap:anywhere}header p{margin-top:5px}
button,input{font:inherit;accent-color:var(--a)}
button,label{cursor:pointer}button{color:var(--fg);background:white;border:1px solid #b8cfd4;border-radius:7px;padding:6px 12px}
button:hover{background:#e5f3ef}button:disabled{opacity:.4;cursor:default}
button:focus-visible,input:focus-visible,canvas:focus-visible{outline:3px solid #ed9238;outline-offset:3px}
#save{background:var(--a);border-color:var(--a);color:white;padding:9px 15px}
section{margin-top:16px;padding:17px 20px;background:white;border:1px solid var(--line);border-radius:14px}
.time strong{min-width:122px}.time small{min-width:64px;text-align:center}
input[type=checkbox]{width:17px;height:17px;vertical-align:-3px;margin-right:6px}
input[type=range]{width:100%;margin:10px 0 16px;cursor:pointer}
.maps{display:grid;grid-template-columns:1fr 1fr;gap:20px}
figcaption{margin-bottom:8px}figcaption b{font-size:19px}figcaption span{font-size:14px;color:var(--slate)}
canvas{display:block}figure canvas{width:100%;height:auto;image-rendering:pixelated;cursor:crosshair;touch-action:manipulation}
.legend{max-width:680px;margin:13px auto 0}.legend canvas{width:100%;height:11px;border-radius:3px}
#ticks{display:flex;justify-content:space-between;gap:6px;font-size:13px;color:var(--slate)}
#readout{text-align:center;margin-top:9px;min-height:26px;color:var(--a);font-weight:600}
.stats{gap:24px}.stats>div{flex:1 1 335px;min-width:0}
table{border-collapse:collapse;flex:1 1 455px;min-width:0;text-align:right}
th,td{padding:7px 10px;border-bottom:1px solid var(--line)}
th:first-child,td:first-child{text-align:left}thead th{color:var(--slate);font-weight:500}
tbody th{font-weight:500}tbody tr:first-child>*{background:#e5f4f0;color:#005b53;font-weight:700}
td{white-space:nowrap}#gap{font-size:18px;font-weight:700;margin:4px 0;color:var(--a)}
footer{color:var(--slate);font-size:13px;margin:12px 3px}
#overview{display:inline-block;color:var(--a);text-decoration:underline;text-underline-offset:4px;margin:0 0 15px}
@media(max-width:720px){main{padding:12px}section{padding:12px}.maps{gap:10px}.controls,.time{gap:6px}.stats{gap:10px}figcaption{gap:2px}figcaption span{font-size:12px}figcaption b{font-size:16px}table{min-width:100%}th,td{padding:4px}.time strong{min-width:0}#ticks{font-size:11px}}
@media(max-width:480px){.maps{grid-template-columns:1fr}table{font-size:13px}th,td{padding:5px 3px}#gap{font-size:16px}}
@media print{body{background:white}nav button,#save,#hour,.controls{display:none}section{break-inside:avoid}.maps{margin-top:12px}}
</style></head>
<body><main>
<header><div><h1>__POL__ reconstruction · GFSC</h1><p class="note">GFSC reconstructs concentrations from same-hour measurements and environmental covariates. IDW is an independent benchmark.</p></div></header>
__NOTE__
<section aria-label="Full-domain maps">
<header style="margin-bottom:14px"><div><h2>Concentrations (μg/m³)</h2><p class="note">Both methods preserve the same 55 readings. The remaining 944 cells in this 27 × 37 grid have no direct measurements.</p></div>
<button id="save" type="button">Export PNG</button></header>
<nav><div class="time"><strong id="time"></strong><button id="prev" type="button">Previous</button><small id="counter"></small><button id="next" type="button">Next</button></div>
<div class="controls"><button id="typical" type="button">Typical hour</button><button id="peak" type="button">Highest network median</button>
<label><input type="checkbox" id="contours">Contours</label><label><input type="checkbox" id="markers">Station markers</label></div></nav>
<input type="range" aria-label="Select hour" min="0" step="1" value="0" id="hour">
<div class="maps">
<figure><figcaption><b>GFSC</b><span>Direct model</span></figcaption><canvas id="g" tabindex="0" aria-label="GFSC map. Use arrow keys to select cells."></canvas></figure>
<figure><figcaption><b>IDW</b><span id="power"></span></figcaption><canvas id="d" tabindex="0" aria-label="IDW map. Use arrow keys to select cells."></canvas></figure>
</div>
<div class="legend"><canvas id="scale" width="1000" height="16" aria-label="Common hourly color scale"></canvas><div id="ticks"></div></div>
<p id="readout" aria-live="polite"></p>
<p class="note">Both maps use the same hourly color range and seven contour levels. The contours interpolate between adjacent cell centers. Use the stations and contours to inspect concentric patterns. Rows and columns start at zero.</p>
</section>
<section class="stats" aria-label="Peak statistics">
<div><h2>Around the highest reading</h2><p id="peakInfo"></p><p id="gap"></p>
<p class="note">Average adjacent unmonitored cells for each peak station, then average tied peaks equally. The drop is the reading minus this mean (μg/m³).</p></div>
<table><thead><tr><th>Method</th><th>Adjacent mean</th><th>Drop</th><th>Radial R²</th></tr></thead>
<tbody id="rows"></tbody></table>
<p class="note" id="radial"></p>
</section>
<footer>The original readings and hour indices are preserved. Neither map applies smoothing or clipping. PNG exports use the current display settings.</footer>
</main>
<script id="data" type="application/json">__PAYLOAD__</script>
<script>
"use strict";
const el=id=>document.getElementById(id), data=JSON.parse(el("data").textContent);
const H=27,W=37,N=H*W,T=data.hours.length;
const bytes=Uint8Array.from(atob(data.fields),c=>c.charCodeAt(0)), dv=new DataView(bytes.buffer);
const values=Float64Array.from({length:2*T*N},(_,k)=>dv.getFloat64(8*k,true));
const station=new Set(data.sites.map(([r,c])=>r*W+c));
const canvases=[el("g"),el("d")], slider=el("hour"), mark=el("markers");
const contours=el("contours");
let levels=[], segments=[];
const step=32;
for (const cv of canvases){cv.width=W*step; cv.height=H*step}
const anchors=[[68,1,84],[71,45,123],[59,82,139],[44,114,142],[33,145,140],[39,173,129],[94,201,98],[173,220,48],[253,231,37]];
function color(u){
  const q=u*(anchors.length-1), i=Math.min(anchors.length-2,Math.floor(q)), t=q-i;
  return "rgb("+anchors[i].map((v,k)=>Math.round(v+(anchors[i+1][k]-v)*t)).join(",")+")";
}
const siteLabel="Hover over or select a cell to compare both estimates.";
let current=0, selected=-1, lo=0, hi=1;
function val(m,k){return values[(m*T+current)*N+k]}
function label(x){return Math.abs(x)<1e5?x.toFixed(2):x.toPrecision(4)}
function setColors(ctx,x,y,w,h){
  for(let j=0;j<w;j++){ctx.fillStyle=color(hi===lo ? .5 : j/(w-1));ctx.fillRect(x+j,y,1,h)}
  if(contours.checked){
    const width=Math.max(3,Math.round(w/360));
    levels.forEach((_,j)=>{
      const mid=Math.round(x+w*(j+1)/8);
      ctx.fillStyle="#fff";ctx.fillRect(mid-width/2-1,y,width+2,h);
      ctx.fillStyle="#153242";ctx.fillRect(mid-width/2,y,width,h)
    })
  }
}
// Marching squares on cell centres. No extrapolation beyond the outer centres.
function march(m){
  const result=[];
  for(let r=0;r<H-1;r++)for(let c=0;c<W-1;c++){
    const k=r*W+c, a=val(m,k), b=val(m,k+1), d=val(m,k+W), e=val(m,k+W+1);
    const min=Math.min(a,b,d,e),max=Math.max(a,b,d,e),x=c+.5,y=r+.5;
    for(const z of levels){
      if(z<=min || z>max)continue;
      const points=[];
      if((a>=z)!==(b>=z))points.push([x+(z-a)/(b-a),y]);
      if((b>=z)!==(e>=z))points.push([x+1,y+(z-b)/(e-b)]);
      if((d>=z)!==(e>=z))points.push([x+(z-d)/(e-d),y+1]);
      if((a>=z)!==(d>=z))points.push([x,y+(z-a)/(d-a)]);
      function join(i,j){
        const [x1,y1]=points[i],[x2,y2]=points[j];
        if(x1!==x2 || y1!==y2)result.push([x1,y1,x2,y2])
      }
      if(points.length===2)join(0,1);
      if(points.length===4){
        // Bilinear asymptotic decider for the two saddle orientations.
        const det=(a-z)*(e-z)-(b-z)*(d-z);
        if(det>0){join(0,1);join(2,3)}
        else if(det<0){join(0,3);join(1,2)}
        else{join(0,2);join(1,3)}
      }
    }
  }
  return result
}
function draw(ctx,m,x,y,s,highlight){
  for(let k=0;k<N;k++){
    const u=hi===lo ? .5 : (val(m,k)-lo)/(hi-lo);
    ctx.fillStyle=color(u);
    ctx.fillRect(x+(k%W)*s,y+Math.floor(k/W)*s,s,s)
  }
  if(contours.checked && levels.length){
    if(!segments[m])segments[m]=march(m);
    ctx.beginPath();
    for(const [x1,y1,x2,y2] of segments[m]){
      ctx.moveTo(x+s*x1,y+s*y1);ctx.lineTo(x+s*x2,y+s*y2)
    }
    ctx.lineCap="round";
    ctx.lineWidth=s*.09;ctx.strokeStyle="rgba(255,255,255,.72)";ctx.stroke();
    ctx.lineWidth=s*.039;ctx.strokeStyle="rgba(17,38,50,.86)";ctx.stroke()
  }
  if(mark.checked){
    ctx.lineCap="round";ctx.beginPath();
    for(const [r,c] of data.sites){
      const cx=x+(c+.5)*s, cy=y+(r+.5)*s, arm=.29*s;
      ctx.moveTo(cx-arm,cy);ctx.lineTo(cx+arm,cy);
      ctx.moveTo(cx,cy-arm);ctx.lineTo(cx,cy+arm)
    }
    ctx.lineWidth=s*.16;ctx.strokeStyle="#142532";ctx.stroke();
    ctx.lineWidth=s*.082;ctx.strokeStyle="#fff";ctx.stroke()
  }
  if(highlight && selected>=0){
    const l=x+(selected%W)*s,t=y+Math.floor(selected/W)*s;
    ctx.lineWidth=6;ctx.strokeStyle="#16232f";ctx.strokeRect(l+3,t+3,s-6,s-6);
    ctx.lineWidth=3;ctx.strokeStyle="#fff";ctx.strokeRect(l+3,t+3,s-6,s-6)
  }
}
function paint(){
  canvases.forEach((canvas,m)=>draw(canvas.getContext("2d"),m,0,0,step,true));
  el("readout").textContent=selected<0?siteLabel:
    "Row "+Math.floor(selected/W)+", column "+selected%W+(station.has(selected)?" · Station":"")
    +"　GFSC "+val(0,selected).toFixed(3)+"　IDW "+val(1,selected).toFixed(3)
}
function show(index){
  current=Math.min(T-1,Math.max(0,index)); slider.value=String(current);
  el("prev").disabled=current===0; el("next").disabled=current===T-1;
  el("time").textContent="Hour index "+data.hours[current];
  el("counter").textContent=(current+1)+" / "+T;
  lo=Infinity; hi=-Infinity;
  for(let m=0;m<2;m++)for(let k=0;k<N;k++){const v=val(m,k);lo=Math.min(lo,v);hi=Math.max(hi,v)}
  levels=hi===lo?[]:Array.from({length:7},(_,j)=>lo+(hi-lo)*(j+1)/8);
  segments=[];
  setColors(el("scale").getContext("2d"),0,0,1000,16);
  const ticks=el("ticks");ticks.textContent="";
  for(let j=0;j<=4;j++){
    const span=document.createElement("span");span.textContent=label(lo+(hi-lo)*j/4);ticks.appendChild(span)
  }
  const row=data.diagnostic[current];
  el("peakInfo").textContent="Network median "+label(row.station_median)+", peak "+label(row.station_max)
    +" (stations at peak: "+row.n_max_stations+").";
  el("gap").textContent="Adjacent mean (GFSC − IDW) "+(row.gfsc_neighbor_mean-row.idw_neighbor_mean).toFixed(3);
  el("rows").textContent="";
  for(const m of ["gfsc","idw"]){
    const tr=document.createElement("tr");
    for(const k of ["","_neighbor_mean","_drop","_radial_r2"]){
      const cell=document.createElement(k?"td":"th");
      cell.textContent=!k?m.toUpperCase():row[m+k]===null?"—":row[m+k].toFixed(3);
      tr.appendChild(cell)
    }
    el("rows").appendChild(tr)
  }
  el("radial").textContent="Eligible peak stations this hour: "+row.n_radial_pairs+". A decreasing isotonic fit uses five distance rings in a centered 5 × 5 window. A lower radial R² means distance explains less of the local variation. The calculation requires a complete window, at least two unmonitored cells per ring and variation in both fields. This statistic describes shape, not prediction accuracy.";
  paint()
}
function point(e){
  const box=e.currentTarget.getBoundingClientRect();
  const c=Math.min(W-1,Math.max(0,Math.floor((e.clientX-box.left)/box.width*W)));
  const r=Math.min(H-1,Math.max(0,Math.floor((e.clientY-box.top)/box.height*H)));
  if(selected!==r*W+c){selected=r*W+c;paint()}
}
for(const cv of canvases){
  cv.addEventListener("pointerdown",point);
  cv.addEventListener("pointermove",point);
  cv.addEventListener("pointerleave",e=>{if(e.pointerType==="mouse"){selected=-1;paint()}});
  cv.addEventListener("keydown",e=>{
    if(e.key==="Escape"){selected=-1;paint();return}
    if(!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key))return;
    e.preventDefault();
    const k=selected<0?Math.floor(N/2):selected;
    let c=k%W+(e.key==="ArrowRight")-(e.key==="ArrowLeft");
    let r=Math.floor(k/W)+(e.key==="ArrowDown")-(e.key==="ArrowUp");
    selected=Math.min(H-1,Math.max(0,r))*W+Math.min(W-1,Math.max(0,c));paint()
  })
}
slider.max=String(T-1);
slider.oninput=()=>show(Number(slider.value));mark.onchange=paint;
contours.onchange=()=>{setColors(el("scale").getContext("2d"),0,0,1000,16);paint()};
el("prev").onclick=()=>show(current-1); el("next").onclick=()=>show(current+1);
el("power").textContent=data.power===null?"Inverse distance weighting":"Distance power "+data.power;
el("typical").onclick=()=>show(data.typical);
el("peak").onclick=()=>show(data.peak);
el("save").onclick=()=>{
  const out=document.createElement("canvas"),s=36,left=90,gap=104,top=192,y=top+s*H;
  out.width=2*left+2*W*s+gap;out.height=y+236;
  const ctx=out.getContext("2d");
  ctx.fillStyle="white";ctx.fillRect(0,0,out.width,out.height);
  ctx.fillStyle="#14334a";ctx.font="bold 53px Arial, sans-serif";
  ctx.fillText((data.smoke?"SMOKE TEST ONLY   ":"")+"__POL__  |  Hour index "+data.hours[current],left,80);
  ctx.textAlign="right";ctx.font="36px Arial, sans-serif";
  ctx.fillText((mark.checked?"White crosses: ":"")+"55 monitoring stations  /  27 \u00D7 37 grid",out.width-left,80);
  ctx.textAlign="left";
  for(let m=0;m<2;m++){
    const x=left+m*(gap+W*s);ctx.fillStyle="#14334a";ctx.font="bold 43px Arial, sans-serif";
    ctx.fillText(m===0?"(a) GFSC":data.power===null?"(b) IDW":"(b) IDW  (p = "+data.power+")",x,top-28);
    draw(ctx,m,x,top,s,false)
  }
  const x0=out.width/2-900;
  setColors(ctx,x0,y+46,1800,34);
  ctx.textAlign="center";ctx.fillStyle="#14334a";ctx.font="35px Arial, sans-serif";
  for(let j=0;j<=4;j++)ctx.fillText(label(lo+(hi-lo)*j/4),x0+450*j,y+126);
  ctx.fillText("__POL__ concentration (μg/m³)"+(contours.checked&&levels.length?"   /   7 shared contour levels, linear interpolation":""),out.width/2,y+191);
  const a=document.createElement("a");a.download="__FILE___GFSC_IDW_hour_"+data.hours[current]+".png";
  a.href=out.toDataURL("image/png");a.click()
};
show(data.typical);
</script></body></html>
"""
