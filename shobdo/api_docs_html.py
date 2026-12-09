"""Zero-CDN, XSS-safe (0 innerHTML) dark-obsidian OpenAPI 3.1.0 explorer for `shobdo serve` (`GET /docs`)."""

from __future__ import annotations

import html

from shobdo._version import __model_schema_version__, __version__

API_DOCS_CSP = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'"
)


def render_api_docs_html() -> str:
    """Render a self-contained offline HTML API explorer backed by `/v1/openapi.json`."""
    ver = html.escape(str(__version__))
    schema_ver = html.escape(str(__model_schema_version__))
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Shobdo Local API Explorer v{ver}</title>
  <style>
    :root {{
      --bg: #0B1120; --card: #111827; --sub: #0F172A; --border: #1E293B;
      --ink: #F8FAFC; --muted: #94A3B8; --cyan: #22D3EE; --green: #34D399;
      --amber: #FBBF24; --blue: #60A5FA; --red: #F87171;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
      background: var(--bg); color: var(--ink); line-height: 1.5;
    }}
    header {{
      border-bottom: 1px solid var(--border); padding: 1.25rem 1.5rem;
      background: linear-gradient(180deg, #0F172A 0%, #0B1120 100%);
    }}
    .wrap {{ max-width: 1120px; margin: 0 auto; padding: 1.25rem 1.5rem; }}
    h1 {{ margin: 0 0 0.35rem; font-size: 1.45rem; }}
    .sub {{ color: var(--muted); font-size: 0.92rem; margin: 0; }}
    .pills {{ display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 0.75rem; }}
    .pill {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.78rem;
      padding: 0.25rem 0.6rem; border-radius: 999px; border: 1px solid var(--border);
      background: var(--sub); color: var(--cyan);
    }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 0.9rem; margin-bottom: 1.25rem; }}
    .card {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 1rem 1.1rem;
    }}
    .card h2 {{ margin: 0 0 0.4rem; font-size: 0.95rem; color: var(--cyan); text-transform: uppercase; letter-spacing: 0.04em; }}
    .route {{
      background: var(--card); border: 1px solid var(--border); border-radius: 10px;
      padding: 0.9rem 1rem; margin-bottom: 0.75rem;
    }}
    .route-head {{ display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap; }}
    .method {{
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 700; font-size: 0.78rem;
      padding: 0.18rem 0.55rem; border-radius: 6px; text-transform: uppercase;
    }}
    .m-get {{ background: rgba(52,211,153,0.16); color: var(--green); border: 1px solid rgba(52,211,153,0.4); }}
    .m-post {{ background: rgba(96,165,250,0.16); color: var(--blue); border: 1px solid rgba(96,165,250,0.4); }}
    .path {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; font-size: 0.95rem; }}
    .summary {{ color: var(--muted); font-size: 0.88rem; margin: 0.35rem 0 0.5rem; }}
    pre {{
      background: var(--sub); border: 1px solid var(--border); border-radius: 8px;
      padding: 0.65rem 0.8rem; overflow-x: auto; font-size: 0.8rem; color: #E2E8F0; margin: 0.45rem 0 0;
    }}
    button {{
      background: var(--sub); color: var(--cyan); border: 1px solid var(--border);
      border-radius: 6px; padding: 0.25rem 0.65rem; font-size: 0.78rem; cursor: pointer;
    }}
    button:hover {{ border-color: var(--cyan); }}
    a {{ color: var(--cyan); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.84rem; }}
  </style>
</head>
<body>
  <header>
    <div class="wrap" style="padding:0;">
      <h1>Shobdo Local Inference API Explorer</h1>
      <p class="sub">Zero-CDN, offline, OpenAI-compatible Bangla Edge-AI server (Voice TTS, Ear ASR, Sense 10-Mode, Read OCR).</p>
      <div class="pills">
        <span class="pill">v{ver}</span>
        <span class="pill">schema v{schema_ver}</span>
        <span class="pill">OpenAPI 3.1.0</span>
        <span class="pill"><a href="/v1/openapi.json">/v1/openapi.json</a></span>
        <span class="pill"><a href="/v1/health">/v1/health</a></span>
        <span class="pill"><a href="/v1/models">/v1/models</a></span>
        <span class="pill"><a href="/v1/metrics?format=prometheus">/v1/metrics (Prometheus)</a></span>
      </div>
    </div>
  </header>
  <main class="wrap">
    <section class="grid">
      <div class="card">
        <h2>Server Readiness</h2>
        <div id="health-box" class="mono">Loading /v1/health...</div>
      </div>
      <div class="card">
        <h2>Shipped Model Catalog</h2>
        <div id="models-box" class="mono">Loading /v1/models...</div>
      </div>
      <div class="card">
        <h2>Live Telemetry</h2>
        <div id="metrics-box" class="mono">Loading /v1/metrics...</div>
      </div>
    </section>
    <section>
      <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.75rem;">
        <h2 style="margin:0;font-size:1.1rem;">Endpoints (from /v1/openapi.json)</h2>
        <button id="refresh-btn" type="button">Refresh Live Status</button>
      </div>
      <div id="routes-box" class="mono">Loading /v1/openapi.json...</div>
    </section>
  </main>
  <script>
    (function () {{
      "use strict";
      function el(tag, cls, text) {{
        var node = document.createElement(tag);
        if (cls) node.className = cls;
        if (text !== undefined && text !== null) node.textContent = String(text);
        return node;
      }}
      function buildCurl(method, path) {{
        var origin = window.location.origin;
        if (method === "get") {{
          return "curl -s " + origin + path;
        }}
        if (path === "/v1/audio/speech") {{
          return "curl -s -X POST " + origin + path + " -H 'Content-Type: application/json' -d '{{\"input\":\"আমি বাংলায় গান গাই।\",\"voice\":\"bd_female\"}}' --output out.wav";
        }}
        if (path === "/v1/audio/transcriptions") {{
          return "curl -s -X POST " + origin + path + " -F 'file=@out.wav' -F 'model=shobdo-ear-v1.3' -F 'nbest_lm=true'";
        }}
        if (path === "/v1/sense") {{
          return "curl -s -X POST " + origin + path + " -H 'Content-Type: application/json' -d '{{\"text\":\"kal amar office e meeting ache\",\"mode\":\"<mix>\"}}'";
        }}
        return "curl -s -X POST " + origin + path + " -H 'Content-Type: application/json' -d '{{}}'";
      }}
      async function loadAll() {{
        try {{
          var hRes = await fetch("/v1/health");
          var h = await hRes.json();
          var hb = document.getElementById("health-box");
          hb.textContent = "status=" + h.status + " | loaded=" + (h.loaded_modalities || []).join(",") + " | artifacts=" + h.available_artifacts + "/" + h.total_shipped_artifacts + " | uptime=" + h.uptime_s + "s";
        }} catch (e) {{
          document.getElementById("health-box").textContent = "Error: " + e;
        }}
        try {{
          var mRes = await fetch("/v1/models");
          var m = await mRes.json();
          var mb = document.getElementById("models-box");
          mb.textContent = "release=" + m.release_tag + " | modalities=" + (m.data || []).length + " | shards=" + (m.artifacts || []).length + " | cap=" + Math.round((m.max_file_bytes || 0) / 1e6) + " MB";
        }} catch (e) {{
          document.getElementById("models-box").textContent = "Error: " + e;
        }}
        try {{
          var tRes = await fetch("/v1/metrics");
          var t = await tRes.json();
          var tb = document.getElementById("metrics-box");
          tb.textContent = "requests=" + t.total_requests + " | errors=" + t.total_errors + " | ring=" + t.ring_size;
        }} catch (e) {{
          document.getElementById("metrics-box").textContent = "Error: " + e;
        }}
        try {{
          var sRes = await fetch("/v1/openapi.json");
          var spec = await sRes.json();
          var rb = document.getElementById("routes-box");
          rb.replaceChildren();
          var paths = spec.paths || {{}};
          Object.keys(paths).forEach(function (p) {{
            var methods = paths[p] || {{}};
            Object.keys(methods).forEach(function (method) {{
              var op = methods[method] || {{}};
              var card = el("div", "route");
              var head = el("div", "route-head");
              head.appendChild(el("span", "method m-" + method.toLowerCase(), method.toUpperCase()));
              head.appendChild(el("span", "path", p));
              if (op.tags && op.tags.length) {{
                head.appendChild(el("span", "pill", op.tags[0]));
              }}
              var curlCmd = buildCurl(method.toLowerCase(), p);
              var copyBtn = el("button", "", "Copy curl");
              copyBtn.type = "button";
              copyBtn.addEventListener("click", function () {{
                if (navigator.clipboard && navigator.clipboard.writeText) {{
                  navigator.clipboard.writeText(curlCmd);
                  copyBtn.textContent = "Copied";
                  setTimeout(function () {{ copyBtn.textContent = "Copy curl"; }}, 1200);
                }}
              }});
              head.appendChild(copyBtn);
              card.appendChild(head);
              card.appendChild(el("div", "summary", op.summary || op.description || ""));
              card.appendChild(el("pre", "", curlCmd));
              rb.appendChild(card);
            }});
          }});
        }} catch (e) {{
          document.getElementById("routes-box").textContent = "Error loading /v1/openapi.json: " + e;
        }}
      }}
      document.getElementById("refresh-btn").addEventListener("click", loadAll);
      loadAll();
    }})();
  </script>
</body>
</html>
"""
