"""Generate a self-contained live-progress dashboard (reports/dashboard.html) from
runs/gen_*/{log.csv,result.json}. Re-run to refresh; republish the same file to update
the Artifact URL. Data is embedded (the page reaches nothing external)."""
import csv, glob, json, os, sys, datetime

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNS = os.path.join(ROOT, "runs")
OUT = os.path.join(ROOT, "reports", "dashboard.html")


def meta(tag):
    return {"centered": tag.endswith("_c") or "_c_" in tag or "_c" in tag.split("_")[-1],
            "aug": "aug" in tag, "sensors": "s10k" in tag, "long": "long" in tag,
            "model": "DeepONet" if "deeponet" in tag else "Transolver"}


def load_run(d):
    tag = os.path.basename(d)[4:]  # strip 'gen_'
    rows = []
    with open(os.path.join(d, "log.csv")) as f:
        for r in csv.DictReader(f):
            try:
                rows.append({k: float(r[k]) for k in
                             ("iter", "te_vel", "te_p", "te_wss", "tr_vel", "sec")})
            except (ValueError, KeyError):
                continue
    res = None
    rp = os.path.join(d, "result.json")
    if os.path.exists(rp):
        res = json.load(open(rp))
    done = res is not None
    m = meta(tag)
    cur = rows[-1] if rows else None
    target = int(res["iter"]) if (res and "iter" in res) else None
    return {
        "tag": tag, **m,
        "status": "done" if done else ("running" if rows else "pending"),
        "curve": [[int(r["iter"]), r["te_vel"], r["te_wss"], r["tr_vel"]] for r in rows],
        "final": ({"te_vel": res["test"]["vel"], "te_p": res["test"]["p"],
                   "te_wss": res["test"]["wss"], "tr_vel": res["train"]["vel"],
                   "vel_by_dist": res["test"].get("vel_by_dist"),
                   "dist_edges": res["test"].get("dist_edges_mm"),
                   "params": res.get("params"), "wall_s": res.get("wall_s"),
                   "iter": res.get("iter")}
                  if done else
                  ({"te_vel": cur["te_vel"], "te_p": cur["te_p"], "te_wss": cur["te_wss"],
                    "tr_vel": cur["tr_vel"], "iter": int(cur["iter"])} if cur else {})),
    }


def main():
    runs = [load_run(d) for d in sorted(glob.glob(os.path.join(RUNS, "gen_*")))
            if os.path.exists(os.path.join(d, "log.csv"))]
    now = os.environ.get("STAMP", datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"))
    data = {"runs": runs, "updated": now}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    html = TEMPLATE.replace("/*DATA*/", json.dumps(data))
    with open(OUT, "w") as f:
        f.write(html)
    print(f"wrote {OUT} ({len(runs)} runs)")


TEMPLATE = r"""<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aneumo WSS — training progress</title>
<style>
:root{
  --bg:#f6f8fb; --panel:#ffffff; --ink:#0f1b2a; --muted:#5b6b7f; --line:#e2e8f0;
  --teal:#0ea5b7; --amber:#e08542; --good:#1f9d63; --warn:#c98a1e; --bad:#d24b45;
  --grid:#eef2f7;
  --shadow:0 1px 2px rgba(15,27,42,.05),0 8px 24px rgba(15,27,42,.06);
}
@media (prefers-color-scheme:dark){:root{
  --bg:#0a1120; --panel:#0f1a2c; --ink:#d6e2f0; --muted:#8398b0; --line:#1e2c42;
  --teal:#2bc0d4; --amber:#f0995a; --good:#3fbe7e; --warn:#e0a94a; --bad:#f0736c;
  --grid:#152238; --shadow:0 1px 2px rgba(0,0,0,.4),0 10px 30px rgba(0,0,0,.35);
}}
:root[data-theme="dark"]{
  --bg:#0a1120; --panel:#0f1a2c; --ink:#d6e2f0; --muted:#8398b0; --line:#1e2c42;
  --teal:#2bc0d4; --amber:#f0995a; --good:#3fbe7e; --warn:#e0a94a; --bad:#f0736c;
  --grid:#152238; --shadow:0 1px 2px rgba(0,0,0,.4),0 10px 30px rgba(0,0,0,.35);
}
:root[data-theme="light"]{
  --bg:#f6f8fb; --panel:#ffffff; --ink:#0f1b2a; --muted:#5b6b7f; --line:#e2e8f0;
  --teal:#0ea5b7; --amber:#e08542; --good:#1f9d63; --warn:#c98a1e; --bad:#d24b45;
  --grid:#eef2f7; --shadow:0 1px 2px rgba(15,27,42,.05),0 8px 24px rgba(15,27,42,.06);
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
  font-family:ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  line-height:1.5;-webkit-font-smoothing:antialiased}
.mono{font-family:ui-monospace,"SF Mono","JetBrains Mono",Menlo,monospace;
  font-variant-numeric:tabular-nums}
.wrap{max-width:1120px;margin:0 auto;padding:32px 24px 72px}
header{display:flex;justify-content:space-between;align-items:flex-start;gap:16px;flex-wrap:wrap}
h1{font-size:22px;margin:0 0 2px;letter-spacing:-.01em}
.sub{color:var(--muted);font-size:13px;margin:0}
.eyebrow{text-transform:uppercase;letter-spacing:.14em;font-size:10.5px;color:var(--teal);
  font-weight:700;margin:0 0 6px}
.upd{font-size:11.5px;color:var(--muted);text-align:right}
.dot{display:inline-block;width:7px;height:7px;border-radius:50%;background:var(--good);
  margin-right:5px;vertical-align:middle}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:24px 0}
.tile{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px 18px;
  box-shadow:var(--shadow)}
.tile .lab{font-size:11px;color:var(--muted);text-transform:uppercase;letter-spacing:.08em;margin-bottom:8px}
.tile .big{font-size:26px;font-weight:650;letter-spacing:-.02em}
.tile .big small{font-size:13px;color:var(--muted);font-weight:500}
.tile .cap{font-size:12px;color:var(--muted);margin-top:4px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.1em;color:var(--muted);
  margin:34px 0 12px;font-weight:700}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;
  box-shadow:var(--shadow);overflow:hidden}
.tblscroll{overflow-x:auto}
table{width:100%;border-collapse:collapse;font-size:13px;min-width:760px}
th{text-align:right;font-size:10.5px;text-transform:uppercase;letter-spacing:.06em;
  color:var(--muted);font-weight:600;padding:12px 12px 10px;border-bottom:1px solid var(--line)}
th.l,td.l{text-align:left}
td{padding:11px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
tr:last-child td{border-bottom:none}
tbody tr:hover{background:color-mix(in srgb,var(--teal) 6%,transparent)}
.name{font-weight:600;font-size:13px}
.chips{display:flex;gap:5px;margin-top:4px;flex-wrap:wrap}
.chip{font-size:10px;padding:1.5px 7px;border-radius:999px;border:1px solid var(--line);
  color:var(--muted);letter-spacing:.02em}
.chip.on{color:var(--teal);border-color:color-mix(in srgb,var(--teal) 40%,var(--line))}
.pill{display:inline-flex;align-items:center;gap:6px;font-size:11px;font-weight:600;
  padding:3px 9px;border-radius:999px}
.pill .p{width:6px;height:6px;border-radius:50%}
.pill.done{color:var(--good);background:color-mix(in srgb,var(--good) 14%,transparent)}
.pill.done .p{background:var(--good)}
.pill.running{color:var(--warn);background:color-mix(in srgb,var(--warn) 15%,transparent)}
.pill.running .p{background:var(--warn);animation:pulse 1.3s infinite}
.pill.pending{color:var(--muted);background:color-mix(in srgb,var(--muted) 12%,transparent)}
.pill.pending .p{background:var(--muted)}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.25}}
@media (prefers-reduced-motion:reduce){.pill.running .p{animation:none}}
.metric{font-weight:600}
.metric.good{color:var(--good)} .metric.mid{color:var(--warn)} .metric.bad{color:var(--bad)}
.spark{width:104px;height:30px;display:block}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}
@media (max-width:820px){.grid2{grid-template-columns:1fr}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px;
  box-shadow:var(--shadow)}
.card h3{margin:0 0 2px;font-size:14px}
.card .note{font-size:12px;color:var(--muted);margin:0 0 14px}
.legend{display:flex;gap:16px;font-size:11.5px;color:var(--muted);margin-top:10px;flex-wrap:wrap}
.legend b{display:inline-block;width:18px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
.callout{background:color-mix(in srgb,var(--amber) 9%,var(--panel));
  border:1px solid color-mix(in srgb,var(--amber) 30%,var(--line));border-left:3px solid var(--amber);
  border-radius:10px;padding:14px 16px;font-size:13px;margin:18px 0}
.callout b{color:var(--ink)}
footer{color:var(--muted);font-size:11.5px;margin-top:32px;text-align:center;line-height:1.7}
.toggle{background:none;border:1px solid var(--line);color:var(--muted);border-radius:8px;
  padding:6px 10px;font-size:12px;cursor:pointer}
.toggle:hover{color:var(--ink)}
a{color:var(--teal)}
</style>

<div class="wrap">
  <header>
    <div>
      <p class="eyebrow">Aneumo · cerebral-aneurysm hemodynamics</p>
      <h1>WSS prediction — training progress</h1>
      <p class="sub">Transolver vs DeepONet · generalization to held-out geometries (rel-L2, lower is better)</p>
    </div>
    <div>
      <button class="toggle" id="tg">◑ theme</button>
      <p class="upd" id="upd"></p>
    </div>
  </header>

  <div class="tiles" id="tiles"></div>
  <div class="callout" id="callout"></div>

  <h2>Runs</h2>
  <div class="panel tblscroll"><table>
    <thead><tr>
      <th class="l">Run</th><th class="l">Status</th>
      <th>Test&nbsp;vel</th><th>Test&nbsp;WSS</th><th>Test&nbsp;p</th>
      <th>Train&nbsp;vel</th><th>Iter</th><th class="l">Test-vel curve</th>
    </tr></thead>
    <tbody id="rows"></tbody>
  </table></div>

  <h2>Physics-informed track (Phases E–F)</h2>
  <div class="tiles" style="margin:0 0 8px">
    <div class="tile"><div class="lab">F1 · NS residual operator</div>
      <div class="big metric good">0.0%</div>
      <div class="cap">differentiable mesh-free LSQ stencils, validated exact on analytic Poiseuille</div></div>
    <div class="tile"><div class="lab">F2 · is the CFD PDE-consistent?</div>
      <div class="big">0.2–3%<small> core · ~95% wall</small></div>
      <div class="cap">ground-truth residual: resolved interior consistent; near-wall under-resolved by downsampling</div></div>
    <div class="tile"><div class="lab">F3 · overfit gate</div>
      <div class="big">0.26→0.013</div>
      <div class="cap">physics loss cuts model residual 20× — but over-regularizes dense data (vel 7.5%→17%)</div></div>
    <div class="tile"><div class="lab">F4 · sparse recon payoff</div>
      <div class="big metric good">−60%<small> near-wall</small></div>
      <div class="cap">at 200 sensors physics halves near-wall error; benefit grows as data gets sparser</div></div>
  </div>
  <div class="callout"><b>Physics verdict:</b> the NS-residual loss is mechanically powerful but,
    on 30k-downsampled CFD, a strong uniform penalty fights the data near the wall (F2/F3). Its clean
    payoff (F4) is as a regularizer for <b>sparse-measurement</b> reconstruction — exactly the clinical
    WSS-from-few-samples use case — where it cuts near-wall velocity error by 30→60% as sampling thins
    (2000→200 points).</div>

  <h2>Detail</h2>
  <div class="grid2">
    <div class="card">
      <h3>Held-out test velocity vs training iterations</h3>
      <p class="note">Lower is better. Centered runs (per-geometry frame) shown solid.</p>
      <svg id="curves" class="spark" style="width:100%;height:240px"></svg>
      <div class="legend" id="clegend"></div>
    </div>
    <div class="card">
      <h3>Velocity error by distance to wall</h3>
      <p class="note">Nearest-wall bin → far field. The near-wall region determines WSS.</p>
      <svg id="bars" class="spark" style="width:100%;height:240px"></svg>
      <div class="legend" id="blegend"></div>
    </div>
  </div>

  <footer>
    Snapshot dashboard — data embedded at generation time; refreshed as runs report.
    Aneumo dataset is CC-BY-NC-ND (not shown). Code:
    <a href="https://github.com/IsaacLin247/aneurysm-wss-transolver">aneurysm-wss-transolver</a>.
  </footer>
</div>

<script>
const D=/*DATA*/;
const $=s=>document.querySelector(s), cN="http://www.w3.org/2000/svg";
document.getElementById("upd").innerHTML='<span class="dot"></span>updated '+D.updated;

// theme toggle
$("#tg").onclick=()=>{const r=document.documentElement,
  cur=r.getAttribute("data-theme")||(matchMedia("(prefers-color-scheme:dark)").matches?"dark":"light");
  r.setAttribute("data-theme",cur==="dark"?"light":"dark");draw();};

const pct=x=>x==null?"—":(x*100).toFixed(1)+"%";
const cls=x=>x==null?"":(x<0.05?"good":x<0.25?"mid":"bad");
const cvar=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();

// summary tiles
const done=D.runs.filter(r=>r.status==="done");
const centered=done.filter(r=>r.centered), best=centered.concat(done)
  .filter(r=>r.final&&r.final.te_vel!=null).sort((a,b)=>a.final.te_vel-b.final.te_vel)[0];
const running=D.runs.find(r=>r.status==="running");
$("#tiles").innerHTML=[
  best?`<div class="tile"><div class="lab">Best held-out (velocity)</div>
     <div class="big">${pct(best.final.te_vel)}</div>
     <div class="cap">${best.model}${best.centered?" · centered":""}${best.aug?" · aug":""} · WSS ${pct(best.final.te_wss)}</div></div>`:"",
  `<div class="tile"><div class="lab">Runs complete</div><div class="big">${done.length}<small> / ${D.runs.length}</small></div>
     <div class="cap">${running?("running: "+running.tag):"queue idle"}</div></div>`,
  best?`<div class="tile"><div class="lab">Best held-out WSS</div>
     <div class="big">${pct(done.slice().sort((a,b)=>a.final.te_wss-b.final.te_wss)[0].final.te_wss)}</div>
     <div class="cap">wall-shear-stress rel-L2</div></div>`:"",
].join("");

$("#callout").innerHTML=`<b>Where we are:</b> the representation fix (Fourier PE + signed
  distance-to-wall) plus a larger model with LR-warmup broke the plateau to <b>19.5% velocity /
  13.8% WSS</b> on held-out geometries (from DeepONet's 40–50%), near-wall velocity 238%→28%. The
  model now <b>overfits</b> 120 shapes (train 6% vs test 20%), so the <b>200-geometry run is
  training</b> to convert the gap into lower test error. The physics-informed track is complete —
  see the panel below.`;

// rows
function spark(curve, w=104,h=30){
  if(!curve||curve.length<2) return "";
  const xs=curve.map(p=>p[0]), ys=curve.map(p=>p[1]);
  const xmn=Math.min(...xs),xmx=Math.max(...xs),ymn=Math.min(...ys),ymx=Math.max(...ys)||1;
  const X=x=>4+(w-8)*(x-xmn)/((xmx-xmn)||1), Y=y=>h-3-(h-6)*(y-ymn)/((ymx-ymn)||1);
  const d=curve.map((p,i)=>(i?"L":"M")+X(p[0]).toFixed(1)+","+Y(p[1]).toFixed(1)).join(" ");
  const lp=curve[curve.length-1];
  return `<svg class="spark mono" viewBox="0 0 ${w} ${h}"><path d="${d}" fill="none"
     stroke="${cvar('--teal')}" stroke-width="1.5"/><circle cx="${X(lp[0]).toFixed(1)}"
     cy="${Y(lp[1]).toFixed(1)}" r="2" fill="${cvar('--teal')}"/></svg>`;
}
function rowsHTML(){
  return D.runs.map(r=>{
    const f=r.final||{};
    const chips=[r.centered?'<span class="chip on">centered</span>':'<span class="chip">global-norm</span>',
      r.aug?'<span class="chip on">aug</span>':'<span class="chip">no-aug</span>',
      r.sensors?'<span class="chip">10k sensors</span>':'',r.long?'<span class="chip">150k</span>':''].join('');
    return `<tr>
      <td class="l"><div class="name">${r.model}</div><div class="chips">${chips}</div></td>
      <td class="l"><span class="pill ${r.status}"><span class="p"></span>${r.status}</span></td>
      <td class="mono metric ${cls(f.te_vel)}">${pct(f.te_vel)}</td>
      <td class="mono metric ${cls(f.te_wss)}">${pct(f.te_wss)}</td>
      <td class="mono">${pct(f.te_p)}</td>
      <td class="mono">${pct(f.tr_vel)}</td>
      <td class="mono">${f.iter?f.iter.toLocaleString():"—"}</td>
      <td class="l">${spark(r.curve)}</td></tr>`;
  }).join("");
}

// main charts
const PALETTE=['--teal','--amber','--good','--bad','--warn'];
function drawCurves(){
  const svg=$("#curves");svg.innerHTML="";
  const W=svg.clientWidth||520,H=240,pl=44,pb=26,pt=10,pr=10;
  const shown=D.runs.filter(r=>r.curve.length>1);
  if(!shown.length)return;
  const allx=shown.flatMap(r=>r.curve.map(p=>p[0])), ally=shown.flatMap(r=>r.curve.map(p=>p[1]));
  const xmx=Math.max(...allx), ymx=Math.min(1.4,Math.max(...ally)), ymn=0;
  const X=x=>pl+(W-pl-pr)*x/(xmx||1), Y=y=>pt+(H-pt-pb)*(1-(y-ymn)/((ymx-ymn)||1));
  const mk=(t,a)=>{const e=document.createElementNS(cN,t);for(const k in a)e.setAttribute(k,a[k]);return e;};
  for(let i=0;i<=4;i++){const y=ymn+(ymx-ymn)*i/4;
    svg.appendChild(mk("line",{x1:pl,x2:W-pr,y1:Y(y),y2:Y(y),stroke:cvar('--grid'),"stroke-width":1}));
    const tx=mk("text",{x:pl-6,y:Y(y)+3,"text-anchor":"end",fill:cvar('--muted'),"font-size":10,class:"mono"});
    tx.textContent=(y*100).toFixed(0)+"%";svg.appendChild(tx);}
  shown.forEach((r,i)=>{const col=cvar(PALETTE[i%PALETTE.length]);
    const d=r.curve.map((p,j)=>(j?"L":"M")+X(p[0]).toFixed(1)+","+Y(p[1]).toFixed(1)).join(" ");
    svg.appendChild(mk("path",{d,fill:"none",stroke:col,"stroke-width":r.centered?2.4:1.3,
      "stroke-dasharray":r.centered?"":"4 3","stroke-opacity":r.centered?1:.7}));});
  $("#clegend").innerHTML=shown.map((r,i)=>
    `<span><b style="background:${cvar(PALETTE[i%PALETTE.length])}"></b>${r.tag}</span>`).join("");
}
function drawBars(){
  const svg=$("#bars");svg.innerHTML="";
  const W=svg.clientWidth||520,H=240,pl=44,pb=40,pt=10,pr=10;
  const shown=D.runs.filter(r=>r.final&&r.final.vel_by_dist);
  if(!shown.length){svg.innerHTML=`<text x="20" y="30" fill="${cvar('--muted')}" font-size="12">Distance bins appear when a run completes.</text>`;$("#blegend").innerHTML="";return;}
  const nb=shown[0].final.vel_by_dist.length;
  const ymx=Math.min(2.6,Math.max(...shown.flatMap(r=>r.final.vel_by_dist)));
  const mk=(t,a)=>{const e=document.createElementNS(cN,t);for(const k in a)e.setAttribute(k,a[k]);return e;};
  const Y=y=>pt+(H-pt-pb)*(1-Math.min(y,ymx)/ymx);
  for(let i=0;i<=4;i++){const y=ymx*i/4;
    svg.appendChild(mk("line",{x1:pl,x2:W-pr,y1:Y(y),y2:Y(y),stroke:cvar('--grid'),"stroke-width":1}));
    const tx=mk("text",{x:pl-6,y:Y(y)+3,"text-anchor":"end",fill:cvar('--muted'),"font-size":10,class:"mono"});
    tx.textContent=(y*100).toFixed(0)+"%";svg.appendChild(tx);}
  const gw=(W-pl-pr)/nb, bw=gw/(shown.length+1);
  shown.forEach((r,si)=>{const col=cvar(PALETTE[si%PALETTE.length]);
    r.final.vel_by_dist.forEach((v,bi)=>{const x=pl+gw*bi+bw*si+bw*0.5;
      svg.appendChild(mk("rect",{x:x.toFixed(1),y:Y(v).toFixed(1),width:(bw*0.9).toFixed(1),
        height:(H-pb-Y(v)).toFixed(1),fill:col,rx:1.5,"fill-opacity":r.centered?.95:.6}));});});
  for(let bi=0;bi<nb;bi++){const tx=mk("text",{x:pl+gw*bi+gw/2,y:H-pb+16,"text-anchor":"middle",
    fill:cvar('--muted'),"font-size":10,class:"mono"});tx.textContent=bi===0?"wall":(bi===nb-1?"far":bi+1);svg.appendChild(tx);}
  const lx=mk("text",{x:(pl+W)/2,y:H-6,"text-anchor":"middle",fill:cvar('--muted'),"font-size":10});
  lx.textContent="distance-to-wall bin (near → far)";svg.appendChild(lx);
  $("#blegend").innerHTML=shown.map((r,i)=>
    `<span><b style="background:${cvar(PALETTE[i%PALETTE.length])}"></b>${r.tag}</span>`).join("");
}
function draw(){$("#rows").innerHTML=rowsHTML();drawCurves();drawBars();}
draw();addEventListener("resize",()=>{drawCurves();drawBars();});
</script>
"""

if __name__ == "__main__":
    main()
