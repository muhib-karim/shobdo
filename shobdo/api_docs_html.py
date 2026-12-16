"""Zero-CDN, XSS-safe (0 innerHTML) dark-obsidian OpenAPI 3.1.0 explorer for `shobdo serve` (`GET /docs`)."""

from __future__ import annotations
import html
from shobdo._version import __model_schema_version__, __version__

API_DOCS_CSP = (
    "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'"
)


def render_api_docs_html() -> str:
    """Render a self-contained offline HTML API explorer backed by `/v1/openapi.json`."""
    ver = html.escape(str(__version__))
    schema_ver = html.escape(str(__model_schema_version__))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Shobdo Local API Explorer v{ver}</title><style>
:root{{--bg:#0B1120;--card:#111827;--sub:#0F172A;--border:#1E293B;--ink:#F8FAFC;--muted:#94A3B8;--cyan:#22D3EE;--green:#34D399;--blue:#60A5FA;}}
*{{box-sizing:border-box;}}body{{margin:0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;background:var(--bg);color:var(--ink);line-height:1.5;}}
header{{border-bottom:1px solid var(--border);padding:1.25rem 1.5rem;background:linear-gradient(180deg,#0F172A 0%,#0B1120 100%);}}
.wrap{{max-width:1120px;margin:0 auto;padding:1.25rem 1.5rem;}}h1{{margin:0 0 .35rem;font-size:1.45rem;}}.sub{{color:var(--muted);font-size:.92rem;margin:0;}}
.pills{{display:flex;flex-wrap:wrap;gap:.5rem;margin-top:.75rem;}}
.pill{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.78rem;padding:.25rem .6rem;border-radius:999px;border:1px solid var(--border);background:var(--sub);color:var(--cyan);}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:.9rem;margin-bottom:1.25rem;}}
.card{{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:1rem 1.1rem;}}
.card h2{{margin:0 0 .4rem;font-size:.95rem;color:var(--cyan);text-transform:uppercase;letter-spacing:.04em;}}
.route{{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:.9rem 1rem;margin-bottom:.75rem;}}
.route-head{{display:flex;align-items:center;gap:.6rem;flex-wrap:wrap;}}
.method{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-weight:700;font-size:.78rem;padding:.18rem .55rem;border-radius:6px;text-transform:uppercase;}}
.m-get{{background:rgba(52,211,153,.16);color:var(--green);border:1px solid rgba(52,211,153,.4);}}
.m-post{{background:rgba(96,165,250,.16);color:var(--blue);border:1px solid rgba(96,165,250,.4);}}
.path{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-weight:600;font-size:.95rem;}}
.summary{{color:var(--muted);font-size:.88rem;margin:.35rem 0 .5rem;}}
pre{{background:var(--sub);border:1px solid var(--border);border-radius:8px;padding:.65rem .8rem;overflow-x:auto;font-size:.8rem;color:#E2E8F0;margin:.45rem 0 0;}}
button{{background:var(--sub);color:var(--cyan);border:1px solid var(--border);border-radius:6px;padding:.25rem .65rem;font-size:.78rem;cursor:pointer;}}
button:hover{{border-color:var(--cyan);}}a{{color:var(--cyan);text-decoration:none;}}a:hover{{text-decoration:underline;}}
.mono{{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:.84rem;}}
</style></head><body><header><div class="wrap" style="padding:0;">
<h1>Shobdo Local Inference API Explorer</h1>
<p class="sub">Zero-CDN, offline, OpenAI-compatible Bangla Edge-AI server (Voice TTS, Ear ASR, Sense 10-Mode, Read OCR).</p>
<div class="pills"><span class="pill">v{ver}</span><span class="pill">schema v{schema_ver}</span><span class="pill">OpenAPI 3.1.0</span>
<span class="pill"><a href="/v1/openapi.json">/v1/openapi.json</a></span><span class="pill"><a href="/v1/health">/v1/health</a></span>
<span class="pill"><a href="/v1/models">/v1/models</a></span><span class="pill"><a href="/v1/metrics?format=prometheus">/v1/metrics (Prometheus)</a></span></div></div></header>
<main class="wrap"><section class="grid">
<div class="card"><h2>Server Readiness</h2><div id="health-box" class="mono">Loading /v1/health...</div></div>
<div class="card"><h2>Shipped Model Catalog</h2><div id="models-box" class="mono">Loading /v1/models...</div></div>
<div class="card"><h2>Live Telemetry</h2><div id="metrics-box" class="mono">Loading /v1/metrics...</div></div>
</section><section><div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:.75rem;">
<h2 style="margin:0;font-size:1.1rem;">Endpoints (from /v1/openapi.json)</h2><button id="refresh-btn" type="button">Refresh Live Status</button></div>
<div id="routes-box" class="mono">Loading /v1/openapi.json...</div></section></main><script>(function(){{"use strict";
function el(t,c,x){{var n=document.createElement(t);if(c)n.className=c;if(x!==undefined&&x!==null)n.textContent=String(x);return n;}}
function buildCurl(m,p){{var o=window.location.origin;if(m==="get")return "curl -s "+o+p;
if(p==="/v1/audio/speech")return "curl -s -X POST "+o+p+" -H 'Content-Type: application/json' -d '{{\"input\":\"আমি বাংলায় গান গাই।\",\"voice\":\"bd_female\"}}' --output out.wav";
if(p==="/v1/audio/transcriptions")return "curl -s -X POST "+o+p+" -F 'file=@out.wav' -F 'model=shobdo-ear-v1.3' -F 'nbest_lm=true'";
if(p==="/v1/sense")return "curl -s -X POST "+o+p+" -H 'Content-Type: application/json' -d '{{\"text\":\"kal amar office e meeting ache\",\"mode\":\"<mix>\"}}'";
return "curl -s -X POST "+o+p+" -H 'Content-Type: application/json' -d '{{}}'";}}
async function fetchBox(id,url,fmt){{try{{var r=await fetch(url);var d=await r.json();document.getElementById(id).textContent=fmt(d);}}catch(e){{document.getElementById(id).textContent="Error: "+e;}}}}
async function loadAll(){{
fetchBox("health-box","/v1/health",function(h){{return "status="+h.status+" | loaded="+(h.loaded_modalities||[]).join(",")+" | artifacts="+h.available_artifacts+"/"+h.total_shipped_artifacts+" | uptime="+h.uptime_s+"s";}});
fetchBox("models-box","/v1/models",function(m){{return "release="+m.release_tag+" | modalities="+(m.data||[]).length+" | shards="+(m.artifacts||[]).length+" | cap="+Math.round((m.max_file_bytes||0)/1e6)+" MB";}});
fetchBox("metrics-box","/v1/metrics",function(t){{return "requests="+t.total_requests+" | errors="+t.total_errors+" | ring="+t.ring_size;}});
try{{var spec=await(await fetch("/v1/openapi.json")).json();var rb=document.getElementById("routes-box");rb.replaceChildren();var paths=spec.paths||{{}};
Object.keys(paths).forEach(function(p){{var ms=paths[p]||{{}};Object.keys(ms).forEach(function(method){{var op=ms[method]||{{}},card=el("div","route"),head=el("div","route-head");
head.appendChild(el("span","method m-"+method.toLowerCase(),method.toUpperCase()));head.appendChild(el("span","path",p));
if(op.tags&&op.tags.length)head.appendChild(el("span","pill",op.tags[0]));
var curlCmd=buildCurl(method.toLowerCase(),p),btn=el("button","","Copy curl");btn.type="button";
btn.addEventListener("click",function(){{if(navigator.clipboard&&navigator.clipboard.writeText){{navigator.clipboard.writeText(curlCmd);btn.textContent="Copied";setTimeout(function(){{btn.textContent="Copy curl";}},1200);}}}});
head.appendChild(btn);card.appendChild(head);card.appendChild(el("div","summary",op.summary||op.description||""));card.appendChild(el("pre","",curlCmd));rb.appendChild(card);}});}});
}}catch(e){{document.getElementById("routes-box").textContent="Error loading /v1/openapi.json: "+e;}}}}
document.getElementById("refresh-btn").addEventListener("click",loadAll);loadAll();}})();</script></body></html>"""
