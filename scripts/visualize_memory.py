"""Render the memory v2 graph as a self-contained HTML atlas.

Reads ``nodes`` and ``edges`` from the SQLite database (read-only) and writes a
single HTML file with the two memory layers distinguished:

- layer 1: ``fact`` nodes
- layer 2: ``association`` / ``imagination`` nodes, linked by ``edges``
  (``supports`` / ``qualifies`` / ``contradicts``)

Usage::

    uv run python scripts/visualize_memory.py
    uv run python scripts/visualize_memory.py --serve --open
    uv run python scripts/visualize_memory.py --db data/memory/ani_memory.sqlite3
    uv run python scripts/visualize_memory.py --out tmp/memory_graph.html --open
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import webbrowser
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.memory import DEFAULT_DB_PATH  # noqa: E402
from brain.memory.topics import infer_topic_emoji, split_topic_label  # noqa: E402


def _collect_nodes(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Read nodes with their Topic name/emoji resolved from the registry.

    Transitional adapter: an unmigrated legacy database still has the string
    ``nodes.topic`` column; resolve it for display without rewriting the DB.
    Remove this fallback once the topics migration has landed everywhere.
    """
    try:
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(nodes)").fetchall()
        }
    except sqlite3.OperationalError:
        return []
    if not columns:
        return []
    has_topics = bool(
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'topics'"
        ).fetchone()
    )
    if "topic_id" in columns and has_topics:
        rows = conn.execute(
            """
            SELECT nodes.*, t.name AS topic_name, t.emoji AS topic_emoji
            FROM nodes
            LEFT JOIN topics AS t ON t.id = nodes.topic_id
            ORDER BY nodes.type, nodes.happened_at, nodes.id
            """
        ).fetchall()
        return [
            {
                "id": row["id"],
                "type": row["type"],
                "content": row["content"],
                "topic_id": row["topic_id"],
                "topic_name": row["topic_name"],
                "topic_emoji": row["topic_emoji"],
                "keywords": [k for k in (row["keywords"] or "").split() if k],
                "with_whom": row["with_whom"],
                "happened_at": row["happened_at"],
                "created_at": row["created_at"],
                "confidence": row["confidence"],
                "updated_at": row["updated_at"],
            }
            for row in rows
        ]
    rows = conn.execute("SELECT * FROM nodes ORDER BY type, happened_at, id").fetchall()
    nodes: list[dict[str, Any]] = []
    for row in rows:
        label = row["topic"] if "topic" in columns else None
        split = split_topic_label(label) if label else None
        name, emoji = split if split is not None else (None, None)
        if name and not emoji:
            emoji = infer_topic_emoji(name)
        nodes.append(
            {
                "id": row["id"],
                "type": row["type"],
                "content": row["content"],
                "topic_id": None,
                "topic_name": name,
                "topic_emoji": emoji,
                "keywords": [k for k in (row["keywords"] or "").split() if k],
                "with_whom": row["with_whom"],
                "happened_at": row["happened_at"],
                "created_at": row["created_at"],
                "confidence": row["confidence"],
                "updated_at": row["updated_at"],
            }
        )
    return nodes


def collect_graph(db: Path) -> dict[str, Any]:
    """Read nodes and edges from ``db``; missing tables yield an empty graph."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        nodes = _collect_nodes(conn)
        try:
            edge_rows = [
                dict(row)
                for row in conn.execute(
                    "SELECT * FROM edges ORDER BY created_at, source_id, target_id"
                )
            ]
        except sqlite3.OperationalError:
            edge_rows = []
    finally:
        conn.close()
    node_ids = {node["id"] for node in nodes}
    edges = [
        {
            "source": row["source_id"],
            "target": row["target_id"],
            "kind": row["kind"],
            "created_at": row.get("created_at"),
        }
        for row in edge_rows
        if row["source_id"] in node_ids and row["target_id"] in node_ids
    ]

    by_type = Counter(node["type"] for node in nodes)
    by_kind = Counter(edge["kind"] for edge in edges)
    payload = json.dumps(
        {"nodes": nodes, "edges": edges}, ensure_ascii=False, sort_keys=True
    )
    version = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "database": str(db),
        "version": version,
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "nodes": len(nodes),
            "edges": len(edges),
            "by_type": dict(by_type),
            "by_kind": dict(by_kind),
        },
    }


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ani · Memory Atlas</title>
<style>
:root{
  color-scheme:dark;
  --bg:#1f232b; --bg-glow:#262b35; --panel:#2b303a; --panel-2:#343a46;
  --stage-bg:rgba(20,23,29,.72); --overlay-bg:rgba(24,27,33,.86);
  --line:rgba(216,222,233,.12); --line-strong:rgba(216,222,233,.32);
  --text:#eceff4; --muted:#b8c2d4; --faint:#7b88a1;
  --surface-1:rgba(236,239,244,.03); --surface-2:rgba(236,239,244,.06); --surface-3:rgba(236,239,244,.08); --surface-4:rgba(236,239,244,.09);
  --fact:#9aa3b2; --assoc:#ebcb8b; --imag:#b48ead;
  --fact-fill:rgba(154,163,178,.20); --assoc-fill:rgba(235,203,139,.20); --imag-fill:rgba(180,142,173,.18);
  --fact-border:rgba(154,163,178,.4); --assoc-border:rgba(235,203,139,.42); --imag-border:rgba(180,142,173,.42);
  --supports:#a3be8c; --qualifies:#ebcb8b; --contradicts:#bf616a;
  --edge:rgba(216,222,233,.13); --edge-multi:rgba(216,222,233,.21); --edge-active:rgba(216,222,233,.52);
  --selected-stroke:#eceff4;
  --hint-bg:rgba(235,203,139,.06); --hint-border:rgba(235,203,139,.42);
}
body.light{
  color-scheme:light;
  --bg:#eceff4; --bg-glow:#e5e9f0; --panel:#e5e9f0; --panel-2:#d8dee9;
  --stage-bg:rgba(236,239,244,.62); --overlay-bg:rgba(236,239,244,.9);
  --line:rgba(46,52,64,.14); --line-strong:rgba(46,52,64,.34);
  --text:#2e3440; --muted:#4c566a; --faint:#6c7a94;
  --surface-1:rgba(46,52,64,.04); --surface-2:rgba(46,52,64,.07); --surface-3:rgba(46,52,64,.09); --surface-4:rgba(46,52,64,.11);
  --fact:#5e81ac; --assoc:#b08a3e; --imag:#8f6f8a;
  --fact-fill:rgba(94,129,172,.14); --assoc-fill:rgba(176,138,62,.16); --imag-fill:rgba(143,111,138,.14);
  --fact-border:rgba(94,129,172,.45); --assoc-border:rgba(176,138,62,.45); --imag-border:rgba(143,111,138,.45);
  --supports:#6f8f5f; --qualifies:#b08a3e; --contradicts:#bf616a;
  --edge:rgba(46,52,64,.13); --edge-multi:rgba(46,52,64,.22); --edge-active:rgba(46,52,64,.48);
  --selected-stroke:#2e3440;
  --hint-bg:rgba(176,138,62,.08); --hint-border:rgba(176,138,62,.42);
}
*{box-sizing:border-box}
html,body{height:100%}
body{
  margin:0;overflow:hidden;
  background:radial-gradient(1200px 700px at 18% -12%, var(--bg-glow) 0%, var(--bg) 58%) fixed;
  color:var(--text);
  font:14px/1.5 -apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Roboto,"PingFang SC","Noto Sans SC",sans-serif;
  -webkit-font-smoothing:antialiased;
  display:flex;flex-direction:column;
}
.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
header{display:flex;align-items:flex-end;justify-content:space-between;gap:16px;padding:18px 22px 10px;flex-wrap:wrap}
.kicker{font-size:10px;letter-spacing:.18em;text-transform:uppercase;color:var(--faint)}
h1{margin:2px 0 0;font-size:22px;font-weight:600;letter-spacing:-0.01em}
h1 span{color:var(--faint);font-weight:400;font-size:13px;margin-left:8px;letter-spacing:0}
.stats{display:flex;gap:8px;flex-wrap:wrap}
.stat{display:flex;align-items:baseline;gap:6px;padding:6px 11px;border:1px solid var(--line);border-radius:999px;background:var(--surface-1);font-size:12px;color:var(--muted)}
.stat b{color:var(--text);font-weight:600}
.stat .swatch{width:8px;height:8px;border-radius:50%;display:inline-block}
.toolbar{display:flex;align-items:center;gap:10px;padding:0 22px 12px;flex-wrap:wrap}
.search{display:flex;align-items:center;gap:8px;flex:1;min-width:220px;max-width:440px;border:1px solid var(--line);border-radius:10px;padding:7px 10px;background:var(--surface-1)}
.search:focus-within{border-color:var(--line-strong)}
.search input{flex:1;border:0;outline:0;background:transparent;color:var(--text);font:inherit;min-width:0}
.search input::placeholder{color:var(--faint)}
#search-count{font-size:11px;color:var(--faint);white-space:nowrap}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{border:1px solid var(--line);background:var(--surface-1);color:var(--muted);border-radius:999px;padding:6px 11px;font-size:12px;cursor:pointer;display:inline-flex;align-items:center;gap:6px;font-family:inherit}
.chip .swatch{width:8px;height:8px;border-radius:50%;display:inline-block}
.chip.active{color:var(--text);border-color:var(--line-strong);background:var(--surface-3)}
.chip:not(.active){opacity:.5}
.btn{border:1px solid var(--line);background:var(--surface-1);color:var(--muted);border-radius:10px;padding:7px 11px;font-size:12px;cursor:pointer;font-family:inherit}
.btn:hover{color:var(--text);border-color:var(--line-strong)}
.btn.active{color:var(--text);background:var(--surface-4)}
.playback{display:flex;gap:6px;align-items:center}
.play-status{font-size:11px;color:var(--faint);min-width:96px;white-space:nowrap;font-variant-numeric:tabular-nums}
select.btn{appearance:none;cursor:pointer}
@keyframes nodePop{from{transform:scale(.25);opacity:0}}
@keyframes edgeIn{from{opacity:0}}
.node.just-appeared .node-core{animation:nodePop .38s cubic-bezier(.2,.8,.2,1)}
.edge.just-appeared{animation:edgeIn .45s ease}
main{flex:1;min-height:0;display:flex;gap:14px;padding:0 16px 16px;position:relative}
.stage{
  position:relative;flex:1;min-width:0;border:1px solid var(--line);border-radius:14px;overflow:hidden;
  background-color:var(--stage-bg);
  background-image:radial-gradient(ellipse at 50% 42%,rgba(236,239,244,.035) 0%,transparent 54%),radial-gradient(ellipse at 50% 50%,transparent 58%,rgba(0,0,0,.32) 100%);
}
svg#graph{width:100%;height:100%;display:block;cursor:grab;touch-action:none;user-select:none}
svg#graph.dragging{cursor:grabbing}
.node{cursor:pointer}
.node-core{transform-box:fill-box;transform-origin:center;transition:transform .12s}
.node-hit{fill:transparent;stroke:none;pointer-events:all}
.node-glow{fill:url(#factGlow);pointer-events:none}
.node-shape{fill:var(--fact-fill);stroke:var(--fact);stroke-width:1.5;pointer-events:none;transition:stroke-width .12s,opacity .12s}
.type-association .node-core,.type-imagination .node-core{transition:transform .16s ease,filter .16s ease}
.type-association:hover .node-core,.type-imagination:hover .node-core{transform:scale(1.06);filter:drop-shadow(0 0 5px rgba(235,203,139,.45))}
.type-imagination:hover .node-core{filter:drop-shadow(0 0 5px rgba(180,142,173,.45))}
.type-association.neighbor .node-core,.type-imagination.neighbor .node-core{filter:drop-shadow(0 0 4px rgba(236,239,244,.28))}
.type-association.selected .node-core,.type-imagination.selected .node-core{transform:scale(1.1);filter:drop-shadow(0 0 8px rgba(235,203,139,.62))}
.type-imagination.selected .node-core{filter:drop-shadow(0 0 8px rgba(180,142,173,.62))}
.node:hover .node-label,.node.neighbor .node-label{fill:var(--text)}
.node.selected .node-shape{stroke:var(--selected-stroke);stroke-width:2.2;opacity:1 !important}
.node.neighbor .node-shape{stroke-width:2}
.node-label{fill:var(--muted);font-size:10px;text-anchor:middle;paint-order:stroke fill;stroke:var(--bg);stroke-width:3px;stroke-linejoin:round;pointer-events:none}
.type-association .node-label{fill:var(--assoc)}
.type-imagination .node-label{fill:var(--imag)}
.node.selected .node-label{fill:var(--text)}
.node-icon{font-size:22px;text-anchor:middle;dominant-baseline:central;pointer-events:none;user-select:none;transition:opacity .12s}
.node-icon.fallback{font-size:16px;fill:var(--faint)}
.node.dim{opacity:.14}
.node.hidden{display:none}
.edge{fill:none;stroke:var(--edge);stroke-width:1;opacity:1;transition:opacity .12s,stroke-width .12s,stroke .12s}
.edge.kind-multi{stroke:var(--edge-multi)}
.edge.active{stroke-width:1.5}
.edge.active.kind-supports{stroke:var(--supports)}
.edge.active.kind-qualifies{stroke:var(--qualifies);stroke-dasharray:6 4}
.edge.active.kind-contradicts{stroke:var(--contradicts);stroke-dasharray:2 4}
.edge.active.kind-multi{stroke:var(--edge-active);stroke-width:1.8}
.edge.dim{opacity:.05}
.edge.hidden{display:none}
.stage.no-labels .node-label{display:none}
.legend{position:absolute;left:14px;bottom:12px;display:flex;gap:14px;flex-wrap:wrap;align-items:center;font-size:11px;color:var(--muted);background:var(--overlay-bg);backdrop-filter:blur(6px);padding:7px 11px;border:1px solid var(--line);border-radius:10px;pointer-events:none}
.legend i{display:inline-block;vertical-align:middle;margin-right:5px}
.legend .dot{width:9px;height:9px;border-radius:50%}
.legend .ln{width:16px;height:0;border-top:2px solid}
.legend .ln.multi{border-color:var(--selected-stroke);box-shadow:0 0 6px rgba(236,239,244,.7)}
.legend .sep{width:1px;height:12px;background:var(--line)}
.footer{position:absolute;right:14px;bottom:12px;font-size:10px;color:var(--faint);background:var(--overlay-bg);padding:6px 10px;border-radius:8px;border:1px solid var(--line);max-width:46%;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
#panel{position:absolute;top:16px;right:16px;bottom:16px;width:372px;z-index:20;border:1px solid var(--line);border-radius:14px;background:var(--panel);overflow:auto;padding:18px;box-shadow:0 24px 60px rgba(0,0,0,.45);opacity:0;transform:translateX(28px) scale(.985);transform-origin:right center;pointer-events:none;transition:transform .3s cubic-bezier(.2,.8,.2,1),opacity .22s ease}
#panel.open{opacity:1;transform:none;pointer-events:auto}
.panel-close{position:sticky;top:0;float:right;margin:-6px -6px 0 8px;border:1px solid var(--line);background:var(--surface-1);color:var(--muted);border-radius:8px;width:26px;height:26px;line-height:1;font-size:16px;cursor:pointer;font-family:inherit;z-index:2}
.panel-close:hover{color:var(--text);border-color:var(--line-strong)}
#panel h2{font-size:16px;margin:2px 0 10px;font-weight:600}
#panel h3{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);margin:18px 0 8px}
#panel p{margin:0 0 10px;color:var(--muted);font-size:13px}
.content-text{font-size:14px;line-height:1.58;color:var(--text);margin:12px 0 14px;word-break:break-word}
.meta{display:grid;grid-template-columns:auto 1fr;gap:5px 12px;font-size:12px;margin:0 0 14px}
.meta dt{color:var(--faint)}
.meta dd{margin:0;color:var(--muted);word-break:break-word}
.badge{display:inline-flex;align-items:center;gap:5px;padding:2px 9px;border-radius:999px;font-size:11px;border:1px solid;letter-spacing:.04em}
.badge.fact{color:var(--fact);border-color:var(--fact-border)}
.badge.association{color:var(--assoc);border-color:var(--assoc-border)}
.badge.imagination{color:var(--imag);border-color:var(--imag-border)}
.tag-row{display:flex;gap:6px;flex-wrap:wrap;margin:0 0 10px}
.kw{display:inline-block;margin:0 4px 4px 0;padding:1px 7px;border-radius:6px;background:var(--surface-2);font-size:11px;color:var(--muted)}
.edge-row{display:block;width:100%;text-align:left;background:var(--surface-1);border:1px solid var(--line);border-radius:10px;padding:8px 10px;margin-bottom:6px;color:var(--text);cursor:pointer;font:inherit}
.edge-row:hover{border-color:var(--line-strong);background:var(--surface-2)}
.edge-row .kind{font-size:10px;letter-spacing:.08em;text-transform:uppercase}
.edge-row .neighbor{font-size:12px;color:var(--muted);margin-top:3px;line-height:1.4}
.kind-supports{color:var(--supports)}
.kind-qualifies{color:var(--qualifies)}
.kind-contradicts{color:var(--contradicts)}
.hover-card{position:absolute;left:0;top:0;z-index:15;width:260px;max-width:calc(100% - 20px);pointer-events:none;opacity:0;transform:translateY(4px) scale(.98);transition:opacity .16s ease,transform .16s ease;background:var(--panel);border:1px solid var(--line-strong);border-radius:12px;padding:12px 14px;box-shadow:0 18px 44px rgba(0,0,0,.42)}
.hover-card.visible{opacity:1;transform:none}
.hover-card-arrow{position:absolute;bottom:-6px;width:10px;height:10px;background:var(--panel);border-left:1px solid var(--line-strong);border-top:1px solid var(--line-strong);transform:rotate(225deg);left:var(--arrow-x,50%);margin-left:-5px}
.hover-card.below .hover-card-arrow{bottom:auto;top:-6px;transform:rotate(45deg)}
.hover-title{font-size:13px;font-weight:600;margin:0 0 6px;line-height:1.35;word-break:break-word}
.hover-summary{font-size:12px;line-height:1.5;color:var(--muted);margin:8px 0 0;display:-webkit-box;-webkit-line-clamp:4;-webkit-box-orient:vertical;overflow:hidden;word-break:break-word}
.hint{margin-top:14px;padding:10px 12px;border:1px dashed var(--hint-border);border-radius:10px;color:var(--assoc);font-size:12px;line-height:1.5;background:var(--hint-bg)}
.hint code{color:var(--text);font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11px}
.clear-btn{margin:6px 0 0;border:1px solid var(--line);background:transparent;color:var(--muted);border-radius:8px;padding:5px 10px;font-size:11px;cursor:pointer;font-family:inherit}
.clear-btn:hover{color:var(--text);border-color:var(--line-strong)}
@media (max-width:920px){
  main{flex-direction:column}
  #panel{left:12px;right:12px;top:auto;bottom:12px;width:auto;max-height:55vh;transform:translateY(24px)}
  #panel.open{transform:none}
  header{align-items:flex-start}
}
</style>
</head>
<body>
<header>
  <div>
    <div class="kicker">Ani · Memory v2</div>
    <h1>Memory Atlas <span>两层记忆图谱</span></h1>
  </div>
  <div class="stats" id="stats"></div>
</header>
<div class="toolbar">
  <label class="search">
    <span class="kicker">⌕</span>
    <input id="search" type="search" placeholder="搜索内容 / topic / keywords（按 / 聚焦）" autocomplete="off">
    <span id="search-count"></span>
  </label>
  <div class="chips" id="type-filters"></div>
  <div class="playback">
    <button class="btn" id="play" type="button">▶ 播放</button>
    <select class="btn" id="speed" title="播放速度" aria-label="播放速度">
      <option value="1">1×</option>
      <option value="2">2×</option>
      <option value="4">4×</option>
      <option value="8">8×</option>
    </select>
    <button class="btn" id="skip" type="button">⏭ 跳过</button>
    <span class="play-status" id="play-status"></span>
  </div>
  <button class="btn" id="fit" type="button">适应视图</button>
  <button class="btn active" id="labels" type="button">标签</button>
</div>
<main>
  <section class="stage" id="stage">
    <svg id="graph" xmlns="http://www.w3.org/2000/svg">
      <defs>
        <radialGradient id="factGlow">
          <stop offset="0%" stop-color="#e5e9f0" stop-opacity=".9"></stop>
          <stop offset="45%" stop-color="#e5e9f0" stop-opacity=".28"></stop>
          <stop offset="100%" stop-color="#e5e9f0" stop-opacity="0"></stop>
        </radialGradient>
      </defs>
      <g id="viewport">
        <g id="edges-layer"></g>
        <g id="nodes-layer"></g>
      </g>
    </svg>
    <div class="legend">
      <span><i class="dot" style="background:var(--fact)"></i>Fact 事实</span>
      <span><i class="dot" style="background:var(--assoc)"></i>Association 联想</span>
      <span><i class="dot" style="background:var(--imag)"></i>Imagination 想象</span>
    </div>
    <div class="footer" id="footer"></div>
    <div class="hover-card" id="hover-card" role="tooltip" aria-hidden="true"></div>
  </section>
  <aside id="panel"></aside>
</main>
<script id="memory-data" type="application/json">__MEMORY_DATA__</script>
<script>
(function () {
  "use strict";
  const SVG_NS = "http://www.w3.org/2000/svg";
  const graph = JSON.parse(document.getElementById("memory-data").textContent);
  const TYPE_COLOR = { fact: "var(--fact)", association: "var(--assoc)", imagination: "var(--imag)" };
  const TYPE_LABEL = { fact: "Fact 事实", association: "Association 联想", imagination: "Imagination 想象" };
  const KIND_LABEL = { supports: "supports", qualifies: "qualifies", contradicts: "contradicts" };

  const nodes = graph.nodes.map(function (n) {
    return Object.assign({}, n, {
      x: 0, y: 0, vx: 0, vy: 0, degree: 0, r: 0,
      hay: (n.content + " " + topicLabel(n) + " " + (n.keywords || []).join(" ")).toLowerCase(),
    });
  });
  const nodeById = new Map(nodes.map(function (n) { return [n.id, n]; }));
  const edges = graph.edges.filter(function (e) {
    return nodeById.has(e.source) && nodeById.has(e.target);
  });
  edges.forEach(function (e) {
    nodeById.get(e.source).degree += 1;
    nodeById.get(e.target).degree += 1;
  });

  const stage = document.getElementById("stage");
  const svg = document.getElementById("graph");
  const viewport = document.getElementById("viewport");
  const edgesLayer = document.getElementById("edges-layer");
  const nodesLayer = document.getElementById("nodes-layer");
  const panel = document.getElementById("panel");
  const hoverEl = document.getElementById("hover-card");
  const searchInput = document.getElementById("search");
  const searchCount = document.getElementById("search-count");
  const statsEl = document.getElementById("stats");
  const filtersEl = document.getElementById("type-filters");
  const footerEl = document.getElementById("footer");
  const playBtn = document.getElementById("play");
  const speedSelect = document.getElementById("speed");
  const skipBtn = document.getElementById("skip");
  const playStatus = document.getElementById("play-status");

  const state = {
    selected: null,
    hovered: null,
    query: "",
    types: new Set(["fact", "association", "imagination"]),
    showLabels: true,
    tx: 0, ty: 0, k: 1,
    targetTx: 0, targetTy: 0, targetK: 1,
    cameraReady: false,
    hoverTimer: null,
  };
  let width = 960, height = 640;
  const nodeEls = new Map();
  const edgeEls = [];
  const edgeItemByKey = new Map();
  const playback = {
    active: false,
    playing: false,
    events: [],
    cursor: 0,
    acc: 0,
    stepMs: 100,
    speed: 1,
    lastDate: "",
    revealedNodes: null,
    revealedEdges: null,
  };
  let dragging = null;
  let pan = null;

  function esc(value) {
    return String(value == null ? "" : value).replace(/[&<>"']/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c];
    });
  }
  function clamp(v, lo, hi) { return Math.max(lo, Math.min(hi, v)); }
  function topicLabel(n) {
    const name = String(n.topic_name || "").trim();
    if (!name) return "";
    const emoji = String(n.topic_emoji || "").trim();
    return emoji ? emoji + " " + name : name;
  }
  function shortLabel(n) {
    const source = n.type === "fact" ? n.content : (n.topic_name || n.content);
    const text = String(source || "").replace(/\s+/g, " ").trim();
    return text.length > 26 ? text.slice(0, 25) + "…" : text;
  }
  function displayTitle(n) {
    const name = String(n.topic_name || "").trim();
    if (n.type === "fact") return name || shortLabel(n) || "未分类";
    return topicLabel(n) || shortLabel(n) || "未分类";
  }
  function degreeFactor(n) {
    return clamp((n.degree || 0) / 6, 0, 1);
  }
  function nodeRadius(n) {
    if (n.type === "fact") return 4.5 + 4.5 * degreeFactor(n);
    return 16;
  }

  function placeNodes() {
    const cx = width / 2, cy = height / 2;
    const scale = Math.min(width, height);
    const facts = nodes.filter(function (n) { return n.type === "fact"; });
    const inner = nodes.filter(function (n) { return n.type !== "fact"; });
    facts.forEach(function (n, i) {
      const angle = i * 2.399963 + 0.35;
      const radius = scale * 0.34 * Math.sqrt((i + 0.5) / Math.max(1, facts.length));
      n.x = cx + Math.cos(angle) * radius;
      n.y = cy + Math.sin(angle) * radius * 0.86;
    });
    inner.forEach(function (n, i) {
      const angle = i * 2.399963 + 1.1;
      const radius = scale * 0.16 * Math.sqrt((i + 0.5) / Math.max(1, inner.length));
      n.x = cx + Math.cos(angle) * radius;
      n.y = cy + Math.sin(angle) * radius;
    });
    nodes.forEach(function (n) {
      if (!Number.isFinite(n.x)) { n.x = cx; n.y = cy; }
      n.r = nodeRadius(n);
    });
  }

  // Physics tuning. Repulsion is a steep (power 4) short-range term: weak at long
  // range, but it climbs faster than the edge springs near contact, so linked nodes
  // settle at an atom-like equilibrium around PHYS.ideal instead of collapsing.
  const PHYS = {
    repulsion: 1.6,        // base repulsion strength at repelRadius
    repelRadius: 48,       // distance where base repulsion equals `repulsion`
    repelPower: 4,         // steepness: >2 means short-range repulsion outruns attraction
    ideal: 124,            // edge spring rest length (looser rope spacing)
    spring: 0.006,         // edge attraction stiffness (soft, non-rigid)
    centerPull: 0,         // no global pull: disconnected islands must not be drawn together
    damping: 0.9,          // per-frame velocity retention at 60fps
    maxForce: 32,          // cap so close pairs never explode
    maxSpeed: 22,          // cap node velocity (also caps flick speed)
  };

  function nodeIsActive(n) {
    return !playback.revealedNodes || playback.revealedNodes.has(n.id);
  }
  function edgeIsActive(e) {
    if (playback.revealedNodes && (!playback.revealedNodes.has(e.source) || !playback.revealedNodes.has(e.target))) return false;
    if (playback.revealedEdges && !playback.revealedEdges.has(e.source + "->" + e.target)) return false;
    return true;
  }

  function stepPhysics(dt) {
    if (!nodes.length) return;
    const cx = width / 2, cy = height / 2;
    const dragged = dragging ? dragging.node : null;
    if (dragging && performance.now() - dragging.lastT > 80) {
      const stale = Math.pow(0.8, dt);
      dragging.vx *= stale; dragging.vy *= stale;
    }
    // During chrono playback only revealed nodes take part in forces, so each
    // insertion perturbs (repels / pulls) the already-present network.
    const live = nodes.filter(nodeIsActive);
    for (let i = 0; i < live.length; i++) {
      for (let j = i + 1; j < live.length; j++) {
        const a = live[i], b = live[j];
        let dx = b.x - a.x, dy = b.y - a.y;
        let d2 = dx * dx + dy * dy;
        if (d2 < 1) { dx = (j % 2 ? 1 : -1) * 0.5; dy = (i % 2 ? 1 : -1) * 0.5; d2 = 0.5; }
        const d = Math.sqrt(d2);
        const force = Math.min(PHYS.repulsion * Math.pow(PHYS.repelRadius / d, PHYS.repelPower), PHYS.maxForce) * dt;
        const fx = (dx / d) * force, fy = (dy / d) * force;
        a.vx -= fx; a.vy -= fy; b.vx += fx; b.vy += fy;
      }
    }
    for (const e of edges) {
      if (!edgeIsActive(e)) continue;
      const a = nodeById.get(e.source), b = nodeById.get(e.target);
      if (!a || !b) continue;
      const dx = b.x - a.x, dy = b.y - a.y;
      const d = Math.hypot(dx, dy) || 1;
      const force = (d - PHYS.ideal) * PHYS.spring * dt;
      const fx = (dx / d) * force, fy = (dy / d) * force;
      a.vx += fx; a.vy += fy; b.vx -= fx; b.vy -= fy;
    }
    const damp = Math.pow(PHYS.damping, dt);
    for (const n of live) {
      if (n === dragged) {
        // While dragged the node is pinned to the pointer; pointer velocity is
        // tracked separately so physics forces do not leak into the release flick.
        n.vx = 0; n.vy = 0;
        continue;
      }
      if (PHYS.centerPull) {
        n.vx += (cx - n.x) * PHYS.centerPull * dt;
        n.vy += (cy - n.y) * PHYS.centerPull * dt;
      }
      n.vx *= damp; n.vy *= damp;
      const speed = Math.hypot(n.vx, n.vy);
      if (speed > PHYS.maxSpeed) { n.vx = (n.vx / speed) * PHYS.maxSpeed; n.vy = (n.vy / speed) * PHYS.maxSpeed; }
      n.x += n.vx * dt; n.y += n.vy * dt;
    }
  }

  function simulate(iterations) {
    for (let it = 0; it < iterations; it++) stepPhysics(1);
    nodes.forEach(function (n) { n.vx = 0; n.vy = 0; });
  }

  function buildNode(n) {
    const g = document.createElementNS(SVG_NS, "g");
    g.setAttribute("class", "node type-" + n.type);
    g.dataset.id = n.id;
    const core = document.createElementNS(SVG_NS, "g");
    core.setAttribute("class", "node-core");
    const hit = document.createElementNS(SVG_NS, "circle");
    hit.setAttribute("class", "node-hit");
    hit.setAttribute("r", n.type === "fact" ? Math.max(n.r + 5, 11) : n.r);
    core.append(hit);
    if (n.type === "fact") {
      const t = degreeFactor(n);
      const glow = document.createElementNS(SVG_NS, "circle");
      glow.setAttribute("class", "node-glow");
      glow.setAttribute("r", (n.r * 2.4 + 6).toFixed(2));
      glow.style.opacity = (0.10 + 0.5 * t).toFixed(3);
      const shape = document.createElementNS(SVG_NS, "circle");
      shape.setAttribute("class", "node-shape");
      shape.setAttribute("r", n.r);
      shape.style.opacity = (0.35 + 0.65 * t).toFixed(3);
      core.append(glow, shape);
    } else {
      const icon = document.createElementNS(SVG_NS, "text");
      const emoji = String(n.topic_emoji || "").trim();
      icon.setAttribute("class", "node-icon" + (emoji ? "" : " fallback"));
      icon.setAttribute("text-anchor", "middle");
      icon.setAttribute("dominant-baseline", "central");
      icon.textContent = emoji || "•";
      core.append(icon);
    }
    const label = document.createElementNS(SVG_NS, "text");
    label.setAttribute("class", "node-label");
    label.setAttribute("y", n.type === "fact" ? n.r + 12 : 22);
    label.textContent = shortLabel(n);
    g.append(core, label);
    g.addEventListener("pointerdown", function (event) {
      event.stopPropagation();
      const p = toWorld(event);
      dragging = {
        node: n, ox: p.x - n.x, oy: p.y - n.y,
        sx: event.clientX, sy: event.clientY, moved: false,
        lastT: performance.now(), vx: 0, vy: 0,
      };
      hideHoverCard();
      svg.setPointerCapture(event.pointerId);
    });
    g.addEventListener("pointerenter", function () {
      if (dragging) return;
      state.hovered = n.id;
      applyFilters();
      scheduleHoverCard(n);
    });
    g.addEventListener("pointerleave", function () {
      if (state.hovered === n.id) { state.hovered = null; applyFilters(); }
      if (!state.hoverCard || state.hoverCard.nodeId === n.id) hideHoverCard();
    });
    nodeEls.set(n.id, g);
    nodesLayer.append(g);
  }

  function buildEdges() {
    const groups = new Map();
    for (const e of edges) {
      const key = e.source + "->" + e.target;
      let group = groups.get(key);
      if (!group) {
        group = { source: e.source, target: e.target, kinds: [], createdAt: null };
        groups.set(key, group);
      }
      if (group.kinds.indexOf(e.kind) === -1) group.kinds.push(e.kind);
      if (e.created_at) {
        const at = eventTime(e.created_at);
        if (group.createdAt === null || at < eventTime(group.createdAt)) group.createdAt = e.created_at;
      }
    }
    for (const group of groups.values()) {
      const line = document.createElementNS(SVG_NS, "line");
      const multi = group.kinds.length > 1;
      const kind = multi ? "multi" : (KIND_LABEL[group.kinds[0]] ? group.kinds[0] : "supports");
      line.setAttribute("class", "edge kind-" + kind + (multi ? " multi" : ""));
      const key = group.source + "->" + group.target;
      const item = {
        key: key,
        el: line,
        createdAt: group.createdAt,
        edge: { source: group.source, target: group.target, kind: kind, kinds: group.kinds },
      };
      edgeEls.push(item);
      edgeItemByKey.set(key, item);
      edgesLayer.append(line);
    }
  }

  function eventTime(value) {
    const t = Date.parse(value || "");
    return Number.isFinite(t) ? t : 0;
  }

  function buildTimeline() {
    const events = [];
    nodes.forEach(function (n) {
      events.push({ kind: "node", id: n.id, at: eventTime(n.created_at), date: String(n.created_at || "") });
    });
    edgeEls.forEach(function (item) {
      events.push({ kind: "edge", key: item.key, at: eventTime(item.createdAt), date: String(item.createdAt || "") });
    });
    events.sort(function (a, b) {
      if (a.at !== b.at) return a.at - b.at;
      if (a.kind !== b.kind) return a.kind === "node" ? -1 : 1;
      return String(a.id || a.key).localeCompare(String(b.id || b.key));
    });
    playback.events = events;
    // Target ~9s at 1x regardless of graph size; speed and skip handle long graphs.
    playback.stepMs = events.length ? Math.min(220, Math.max(12, 9000 / events.length)) : 100;
  }

  function flashAppear(el) {
    if (!el) return;
    el.classList.add("just-appeared");
    setTimeout(function () { el.classList.remove("just-appeared"); }, 460);
  }

  function formatPlayDate(value) {
    const match = /^(\d{4})-(\d{2})-(\d{2})/.exec(String(value || ""));
    return match ? match[1] + "-" + match[2] + "-" + match[3] : "";
  }

  function updatePlaybackUi() {
    if (playback.playing) {
      playBtn.textContent = "⏸ 暂停";
    } else if (playback.active) {
      playBtn.textContent = "▶ 继续";
    } else {
      playBtn.textContent = "▶ 播放";
    }
    if (playback.active) {
      const date = formatPlayDate(playback.lastDate);
      playStatus.textContent = (date ? date + " · " : "") + playback.cursor + " / " + playback.events.length;
    } else {
      playStatus.textContent = "";
    }
  }

  function nodeHash(n) {
    let h = 0;
    const s = String(n.id || "");
    for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0;
    return Math.abs(h);
  }

  // Inject a newly revealed node just outside an already-present neighbour and
  // give it a small outward kick, so it visibly springs into the live layout.
  function introduceNode(n) {
    if (!n) return;
    const present = playback.revealedNodes;
    let anchor = null;
    for (const e of edges) {
      let other = null;
      if (e.source === n.id) other = nodeById.get(e.target);
      else if (e.target === n.id) other = nodeById.get(e.source);
      if (other && other.id !== n.id && present.has(other.id)) { anchor = other; break; }
    }
    if (anchor) {
      const angle = ((nodeHash(n) % 360) / 180) * Math.PI;
      const dist = PHYS.ideal * 1.35;
      n.x = anchor.x + Math.cos(angle) * dist;
      n.y = anchor.y + Math.sin(angle) * dist;
    }
    const dx = n.x - width / 2, dy = n.y - height / 2;
    const d = Math.hypot(dx, dy) || 1;
    n.vx = (dx / d) * 1.8;
    n.vy = (dy / d) * 1.8;
  }

  function startPlayback() {
    if (!playback.events.length) buildTimeline();
    playback.active = true;
    playback.playing = true;
    playback.cursor = 0;
    playback.acc = 0;
    playback.lastDate = "";
    playback.revealedNodes = new Set();
    playback.revealedEdges = new Set();
    playback.speed = Number(speedSelect.value) || 1;
    // Restart from the fresh spiral layout so the graph genuinely grows and
    // re-settles with every insertion rather than replaying the final layout.
    placeNodes();
    nodes.forEach(function (n) { n.vx = 0; n.vy = 0; });
    applyFilters();
    updatePlaybackUi();
  }

  function pausePlayback() {
    playback.playing = false;
    updatePlaybackUi();
  }

  function finishPlayback() {
    playback.playing = false;
    playback.active = false;
    playback.cursor = playback.events.length;
    playback.acc = 0;
    playback.lastDate = "";
    playback.revealedNodes = null;
    playback.revealedEdges = null;
    applyFilters();
    fitView();
    updatePlaybackUi();
  }

  function togglePlayback() {
    if (playback.playing) {
      pausePlayback();
    } else if (playback.active && playback.cursor < playback.events.length) {
      playback.playing = true;
      updatePlaybackUi();
    } else {
      startPlayback();
    }
  }

  function clearHoverCardTimer() {
    if (state.hoverTimer) {
      clearTimeout(state.hoverTimer);
      state.hoverTimer = null;
    }
  }
  function hideHoverCard() {
    clearHoverCardTimer();
    state.hoverCard = null;
    hoverEl.classList.remove("visible", "below");
    hoverEl.setAttribute("aria-hidden", "true");
  }
  function scheduleHoverCard(n) {
    clearHoverCardTimer();
    hideHoverCard();
    state.hoverTimer = setTimeout(function () { showHoverCard(n); }, 1200);
  }
  function showHoverCard(n) {
    state.hoverTimer = null;
    if (dragging || state.hovered !== n.id) return;
    hoverEl.innerHTML =
      '<div class="hover-title">' + esc(displayTitle(n)) + '</div>' +
      '<div class="tag-row"><span class="badge ' + esc(n.type) + '">' +
      esc(TYPE_LABEL[n.type] || n.type) + '</span></div>' +
      '<p class="hover-summary">' + esc(n.content) + '</p>' +
      '<div class="hover-card-arrow"></div>';
    state.hoverCard = { nodeId: n.id, visible: true };
    hoverEl.classList.add("visible");
    hoverEl.setAttribute("aria-hidden", "false");
    positionHoverCard();
  }
  function positionHoverCard() {
    const card = state.hoverCard;
    if (!card || !card.visible) return;
    const n = nodeById.get(card.nodeId);
    if (!n) return;
    const sx = n.x * state.k + state.tx;
    const sy = n.y * state.k + state.ty;
    const w = hoverEl.offsetWidth, h = hoverEl.offsetHeight;
    const gap = Math.max(14, n.r * state.k + 12);
    const margin = 10;
    const left = clamp(sx - w / 2, margin, Math.max(margin, width - w - margin));
    const above = sy - gap - h >= margin;
    const top = above
      ? sy - gap - h
      : Math.min(height - h - margin, sy + gap);
    hoverEl.classList.toggle("below", !above);
    hoverEl.style.left = left.toFixed(1) + "px";
    hoverEl.style.top = Math.max(margin, top).toFixed(1) + "px";
    hoverEl.style.setProperty("--arrow-x", clamp(sx - left, 16, Math.max(16, w - 16)).toFixed(1) + "px");
  }

  function renderPositions() {
    for (const n of nodes) {
      const el = nodeEls.get(n.id);
      if (el) el.setAttribute("transform", "translate(" + n.x.toFixed(2) + " " + n.y.toFixed(2) + ")");
    }
    for (const item of edgeEls) {
      const e = item.edge;
      const s = nodeById.get(e.source), t = nodeById.get(e.target);
      if (!s || !t) continue;
      const dx = t.x - s.x, dy = t.y - s.y;
      const d = Math.hypot(dx, dy) || 1;
      const ux = dx / d, uy = dy / d;
      const x1 = s.x + ux * (s.r + 2), y1 = s.y + uy * (s.r + 2);
      const x2 = t.x - ux * (t.r + 2), y2 = t.y - uy * (t.r + 2);
      item.el.setAttribute("x1", x1.toFixed(2));
      item.el.setAttribute("y1", y1.toFixed(2));
      item.el.setAttribute("x2", x2.toFixed(2));
      item.el.setAttribute("y2", y2.toFixed(2));
    }
    positionHoverCard();
  }

  function applyTransform() {
    viewport.setAttribute(
      "transform",
      "translate(" + state.tx.toFixed(2) + " " + state.ty.toFixed(2) + ") scale(" + state.k.toFixed(4) + ")"
    );
  }

  function fitView(instant) {
    const live = nodes.filter(nodeIsActive);
    let targetK, targetTx, targetTy;
    if (!live.length) {
      targetK = 1; targetTx = width / 2; targetTy = height / 2;
    } else {
      let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
      for (const n of live) {
        const pad = n.r + 24;
        minX = Math.min(minX, n.x - pad); maxX = Math.max(maxX, n.x + pad);
        minY = Math.min(minY, n.y - pad); maxY = Math.max(maxY, n.y + pad);
      }
      const pad = 36;
      const bw = Math.max(1, maxX - minX), bh = Math.max(1, maxY - minY);
      targetK = clamp(Math.min((width - pad * 2) / bw, (height - pad * 2) / bh), 0.2, 1.8);
      targetTx = width / 2 - ((minX + maxX) / 2) * targetK;
      targetTy = height / 2 - ((minY + maxY) / 2) * targetK;
    }
    state.targetK = targetK;
    state.targetTx = targetTx;
    state.targetTy = targetTy;
    if (instant || !state.cameraReady) {
      state.cameraReady = true;
      state.k = targetK; state.tx = targetTx; state.ty = targetTy;
      applyTransform();
    }
  }

  // Ease the camera toward the fit target instead of snapping every step; this
  // keeps playback smooth even when new nodes shift the bounding box.
  function easeCamera(dt) {
    const alpha = 1 - Math.pow(0.84, dt);
    const dk = state.targetK - state.k;
    const dx = state.targetTx - state.tx;
    const dy = state.targetTy - state.ty;
    if (Math.abs(dk) < 0.0005 && Math.abs(dx) < 0.05 && Math.abs(dy) < 0.05) {
      if (state.k !== state.targetK || state.tx !== state.targetTx || state.ty !== state.targetTy) {
        state.k = state.targetK; state.tx = state.targetTx; state.ty = state.targetTy;
        applyTransform();
      }
      return;
    }
    state.k += dk * alpha;
    state.tx += dx * alpha;
    state.ty += dy * alpha;
    applyTransform();
  }

  function queryTerms() {
    return state.query.trim().toLowerCase().split(/\s+/).filter(Boolean);
  }
  function matches(node, terms) {
    if (!terms.length) return true;
    return terms.every(function (t) { return node.hay.includes(t); });
  }
  function neighborIds(id) {
    const out = new Set();
    for (const e of edges) {
      if (e.source === id) out.add(e.target);
      if (e.target === id) out.add(e.source);
    }
    return out;
  }

  function applyFilters() {
    const terms = queryTerms();
    const selected = state.selected;
    const focus = state.hovered || selected;
    const neighbors = selected ? neighborIds(selected) : null;
    const revealedNodes = playback.revealedNodes;
    const revealedEdges = playback.revealedEdges;
    let visible = 0, matched = 0;
    for (const n of nodes) {
      const el = nodeEls.get(n.id);
      const revealed = !revealedNodes || revealedNodes.has(n.id);
      const show = state.types.has(n.type) && revealed;
      const ok = matches(n, terms);
      if (show) visible++;
      if (show && ok) matched++;
      el.classList.toggle("hidden", !show);
      el.classList.toggle("dim", terms.length > 0 && !ok);
      el.classList.toggle("selected", selected === n.id);
      el.classList.toggle("neighbor", !!neighbors && neighbors.has(n.id));
    }
    for (const item of edgeEls) {
      const e = item.edge;
      const s = nodeById.get(e.source), t = nodeById.get(e.target);
      const revealed = (!revealedEdges || revealedEdges.has(e.source + "->" + e.target)) &&
        (!revealedNodes || (revealedNodes.has(e.source) && revealedNodes.has(e.target)));
      const show = state.types.has(s.type) && state.types.has(t.type) && revealed;
      let dim = false, active = false;
      if (terms.length) dim = !(matches(s, terms) || matches(t, terms));
      if (focus) {
        if (e.source === focus || e.target === focus) active = true;
        else dim = true;
      }
      item.el.classList.toggle("hidden", !show);
      item.el.classList.toggle("active", active);
      item.el.classList.toggle("dim", dim);
    }
    searchCount.textContent = terms.length ? matched + " / " + visible + " 匹配" : "";
    if (state.hoverCard) {
      const cardNode = nodeById.get(state.hoverCard.nodeId);
      const el = cardNode && nodeEls.get(cardNode.id);
      if (!cardNode || !el || el.classList.contains("hidden")) hideHoverCard();
    }
  }

  function renderStats() {
    const counts = { fact: 0, association: 0, imagination: 0 };
    nodes.forEach(function (n) { counts[n.type] = (counts[n.type] || 0) + 1; });
    const chips = [
      { label: "事实", value: counts.fact, color: TYPE_COLOR.fact },
      { label: "联想", value: counts.association, color: TYPE_COLOR.association },
      { label: "想象", value: counts.imagination, color: TYPE_COLOR.imagination },
    ];
    statsEl.innerHTML = chips.map(function (c) {
      return '<span class="stat"><i class="swatch" style="background:' + c.color + '"></i>' +
        c.label + ' <b>' + c.value + '</b></span>';
    }).join("");
    footerEl.textContent = "generated " + (graph.generated_at || "").slice(0, 19).replace("T", " ") +
      " · " + (graph.database || "");
  }

  function renderFilters() {
    const counts = { fact: 0, association: 0, imagination: 0 };
    nodes.forEach(function (n) { counts[n.type] = (counts[n.type] || 0) + 1; });
    filtersEl.innerHTML = ["fact", "association", "imagination"].map(function (type) {
      const active = state.types.has(type) ? " active" : "";
      return '<button class="chip' + active + '" data-type="' + type + '" type="button">' +
        '<i class="swatch" style="background:' + TYPE_COLOR[type] + '"></i>' +
        TYPE_LABEL[type] + ' ' + (counts[type] || 0) + '</button>';
    }).join("");
  }

  function renderPanel() {
    const selected = state.selected ? nodeById.get(state.selected) : null;
    if (!selected) {
      panel.innerHTML = "";
      panel.classList.remove("open");
      return;
    }
    const n = selected;
    let html = '<button class="panel-close" data-close type="button" aria-label="关闭">×</button>' +
      '<div class="kicker">NODE</div><h2>' + esc(displayTitle(n)) + '</h2>';
    html += '<div class="tag-row"><span class="badge ' + esc(n.type) + '">' + esc(TYPE_LABEL[n.type] || n.type) + '</span></div>';
    html += '<div class="content-text">' + esc(n.content) + '</div>';
    html += '<dl class="meta">';
    if (n.keywords && n.keywords.length) {
      html += '<dt>keywords</dt><dd>' + n.keywords.map(function (k) { return '<span class="kw">' + esc(k) + '</span>'; }).join("") + '</dd>';
    }
    if (n.confidence != null) html += '<dt>confidence</dt><dd>' + esc(Number(n.confidence).toFixed(2)) + '</dd>';
    if (n.happened_at) html += '<dt>happened</dt><dd class="mono">' + esc(n.happened_at) + '</dd>';
    if (n.created_at) html += '<dt>recorded</dt><dd class="mono">' + esc(n.created_at) + '</dd>';
    html += '<dt>id</dt><dd class="mono">' + esc(n.id) + '</dd>';
    html += '</dl>';
    const related = edges.filter(function (e) { return e.source === n.id || e.target === n.id; });
    if (related.length) {
      html += '<h3>关系 · ' + related.length + '</h3>';
      html += related.map(function (e) {
        const outgoing = e.source === n.id;
        const other = nodeById.get(outgoing ? e.target : e.source);
        const arrow = outgoing ? "→" : "←";
        return '<button class="edge-row" data-goto="' + esc(other.id) + '" type="button">' +
          '<span class="kind kind-' + esc(e.kind) + '">' + esc(e.kind) + '</span> ' + arrow +
          ' <span class="mono">' + esc(other.id.slice(0, 8)) + '</span>' +
          '<div class="neighbor">' + esc(displayTitle(other)) + '</div></button>';
      }).join("");
    } else {
      html += '<h3>关系 · 0</h3><p>这个节点还没有边。</p>';
    }
    html += '<button class="clear-btn" data-clear type="button">清除选择</button>';
    panel.innerHTML = html;
    panel.classList.add("open");
  }

  function selectNode(id) {
    hideHoverCard();
    state.selected = id;
    applyFilters();
    renderPanel();
  }

  function toWorld(event) {
    const rect = svg.getBoundingClientRect();
    return {
      x: (event.clientX - rect.left - state.tx) / state.k,
      y: (event.clientY - rect.top - state.ty) / state.k,
    };
  }

  window.addEventListener("pointermove", function (event) {
    if (dragging) {
      if (Math.hypot(event.clientX - dragging.sx, event.clientY - dragging.sy) > 3) dragging.moved = true;
      const p = toWorld(event);
      const nx = p.x - dragging.ox, ny = p.y - dragging.oy;
      const now = performance.now();
      const frames = Math.max(1, (now - dragging.lastT) / 16.667);
      const node = dragging.node;
      // Track pointer velocity so releasing a flick keeps its momentum.
      dragging.vx = dragging.vx * 0.4 + ((nx - node.x) / frames) * 0.6;
      dragging.vy = dragging.vy * 0.4 + ((ny - node.y) / frames) * 0.6;
      dragging.lastT = now;
      node.x = nx; node.y = ny;
    } else if (pan) {
      if (Math.hypot(event.clientX - pan.startX, event.clientY - pan.startY) > 3) pan.moved = true;
      state.tx = pan.tx + (event.clientX - pan.startX);
      state.ty = pan.ty + (event.clientY - pan.startY);
      state.targetTx = state.tx; state.targetTy = state.ty;
      applyTransform();
    }
  });
  window.addEventListener("pointerup", function () {
    if (dragging) {
      const wasClick = !dragging.moved;
      const id = dragging.node.id;
      if (wasClick) {
        dragging.node.vx = 0; dragging.node.vy = 0;
      } else {
        // On release the node keeps the pointer's last velocity and coasts to
        // rest via damping, while edges and repulsion pull on it again.
        dragging.node.vx = dragging.vx;
        dragging.node.vy = dragging.vy;
      }
      dragging = null;
      if (wasClick) selectNode(id);
    } else if (pan && !pan.moved && state.selected) {
      // Click on empty canvas clears the focus/selection.
      selectNode(null);
    }
    pan = null;
    svg.classList.remove("dragging");
  });

  svg.addEventListener("pointerdown", function (event) {
    if (event.target.closest && event.target.closest(".node")) return;
    hideHoverCard();
    pan = { startX: event.clientX, startY: event.clientY, tx: state.tx, ty: state.ty, moved: false };
    svg.classList.add("dragging");
    svg.setPointerCapture(event.pointerId);
  });
  svg.addEventListener("wheel", function (event) {
    event.preventDefault();
    const rect = svg.getBoundingClientRect();
    const mx = event.clientX - rect.left, my = event.clientY - rect.top;
    const factor = Math.exp(-event.deltaY * 0.0014);
    const nextK = clamp(state.k * factor, 0.2, 5);
    const wx = (mx - state.tx) / state.k;
    const wy = (my - state.ty) / state.k;
    state.tx = mx - wx * nextK;
    state.ty = my - wy * nextK;
    state.k = nextK;
    state.targetTx = state.tx; state.targetTy = state.ty; state.targetK = state.k;
    applyTransform();
  }, { passive: false });

  searchInput.addEventListener("input", function () {
    state.query = searchInput.value;
    applyFilters();
  });
  window.addEventListener("keydown", function (event) {
    if (event.key === "/" && document.activeElement !== searchInput) {
      event.preventDefault();
      searchInput.focus();
    } else if (event.key === "Escape") {
      if (document.activeElement === searchInput) {
        searchInput.value = "";
        state.query = "";
        searchInput.blur();
        applyFilters();
      } else if (state.selected) {
        selectNode(null);
      }
    }
  });
  filtersEl.addEventListener("click", function (event) {
    const btn = event.target.closest("[data-type]");
    if (!btn) return;
    const type = btn.dataset.type;
    if (state.types.has(type)) {
      if (state.types.size === 1) return;
      state.types.delete(type);
    } else {
      state.types.add(type);
    }
    renderFilters();
    applyFilters();
  });
  document.getElementById("labels").addEventListener("click", function (event) {
    state.showLabels = !state.showLabels;
    stage.classList.toggle("no-labels", !state.showLabels);
    event.currentTarget.classList.toggle("active", state.showLabels);
  });
  document.getElementById("fit").addEventListener("click", function () { fitView(); });
  playBtn.addEventListener("click", togglePlayback);
  skipBtn.addEventListener("click", finishPlayback);
  speedSelect.addEventListener("change", function () {
    playback.speed = Number(speedSelect.value) || 1;
  });
  // Fixed dark atlas for now; body.light CSS is kept for a later pass.
  panel.addEventListener("click", function (event) {
    const goto = event.target.closest("[data-goto]");
    if (goto) { selectNode(goto.dataset.goto); return; }
    if (event.target.closest("[data-clear]") || event.target.closest("[data-close]")) selectNode(null);
  });

  function resize() {
    const rect = stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const first = width === 960 && height === 640;
    width = rect.width;
    height = rect.height;
    if (first) {
      placeNodes();
      simulate(600);
      nodes.forEach(buildNode);
      buildEdges();
      renderPositions();
    }
    fitView();
  }
  window.addEventListener("resize", resize);

  renderStats();
  renderFilters();
  renderPanel();
  resize();
  if (width === 960 && height === 640) {
    placeNodes();
    simulate(600);
    nodes.forEach(buildNode);
    buildEdges();
    renderPositions();
    fitView();
  }
  applyFilters();
  renderPanel();

  let lastFrame = 0;
  function frame(now) {
    const dt = lastFrame ? Math.min(3, (now - lastFrame) / 16.667) : 1;
    const realMs = lastFrame ? Math.min(100, now - lastFrame) : 16.667;
    lastFrame = now;
    stepPhysics(dt);
    renderPositions();
    easeCamera(dt);
    if (playback.playing) {
      playback.acc += realMs * playback.speed;
      const appeared = [];
      let changed = false;
      while (playback.cursor < playback.events.length && playback.acc >= playback.stepMs) {
        const ev = playback.events[playback.cursor++];
        playback.acc -= playback.stepMs;
        changed = true;
        if (ev.kind === "node") {
          playback.revealedNodes.add(ev.id);
          introduceNode(nodeById.get(ev.id));
          appeared.push(nodeEls.get(ev.id));
        } else {
          playback.revealedEdges.add(ev.key);
          const item = edgeItemByKey.get(ev.key);
          if (item) appeared.push(item.el);
        }
        if (ev.date) playback.lastDate = ev.date;
      }
      if (playback.cursor >= playback.events.length) {
        finishPlayback();
      } else {
        if (changed) {
          applyFilters();
          fitView();
          appeared.forEach(function (el) {
            if (el && !el.classList.contains("hidden")) flashAppear(el);
          });
          updatePlaybackUi();
        }
      }
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);

  const liveEnabled = location.protocol === "http:" || location.protocol === "https:";
  let liveVersion = graph.version || null;
  async function checkForUpdate() {
    if (!liveEnabled) return;
    try {
      const response = await fetch("/api/version", { cache: "no-store" });
      if (!response.ok) return;
      const payload = await response.json();
      if (!payload.version) return;
      if (liveVersion === null) {
        liveVersion = payload.version;
        return;
      }
      if (payload.version !== liveVersion) location.reload();
    } catch (err) {
      /* server unavailable; keep showing the last graph */
    }
  }
  if (liveEnabled) setInterval(checkForUpdate, 1500);
})();
</script>
</body>
</html>
"""


def render_html(graph: dict[str, Any]) -> str:
    """Return a self-contained HTML document for ``graph``."""
    data = json.dumps(graph, ensure_ascii=False).replace("</", "<\\/")
    return _HTML_TEMPLATE.replace("__MEMORY_DATA__", data)


def write_graph(db: Path, out: Path) -> Path:
    """Write the HTML atlas for ``db`` to ``out`` and return ``out``."""
    graph = collect_graph(db)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(graph), encoding="utf-8")
    return out


class _LiveHandler(BaseHTTPRequestHandler):
    """Serve the live atlas; re-reads the database on every request."""

    server_version = "AniMemoryAtlas/1.0"

    def do_GET(self) -> None:
        path = self.path.split("?", 1)[0]
        db: Path = self.server.db_path  # type: ignore[attr-defined]
        try:
            if path in ("/", "/index.html"):
                body = render_html(collect_graph(db)).encode("utf-8")
                status, content_type = 200, "text/html; charset=utf-8"
            elif path == "/api/version":
                body = json.dumps({"version": collect_graph(db)["version"]}).encode(
                    "utf-8"
                )
                status, content_type = 200, "application/json"
            elif path == "/api/graph":
                body = json.dumps(collect_graph(db), ensure_ascii=False).encode("utf-8")
                status, content_type = 200, "application/json"
            else:
                body = b"not found"
                status, content_type = 404, "text/plain; charset=utf-8"
        except (sqlite3.Error, OSError) as exc:
            body = json.dumps({"error": str(exc)}).encode("utf-8")
            status, content_type = 503, "application/json"
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def make_server(
    db: Path, host: str = "127.0.0.1", port: int = 8765
) -> ThreadingHTTPServer:
    """Create a live atlas server that reads ``db`` fresh on each request."""
    server = ThreadingHTTPServer((host, port), _LiveHandler)
    server.db_path = db  # type: ignore[attr-defined]
    server.daemon_threads = True
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH))
    parser.add_argument(
        "--out",
        default=str(Path("tmp") / "memory_graph.html"),
        help="output HTML path (default: tmp/memory_graph.html)",
    )
    parser.add_argument("--open", action="store_true", help="open in the browser")
    parser.add_argument(
        "--serve",
        action="store_true",
        help="serve a live view that re-reads the database when it changes",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    db = Path(args.db)
    if not db.exists():
        print(f"no database at {db}", file=sys.stderr)
        return 1
    if args.serve:
        server = make_server(db, args.host, args.port)
        host, port = server.server_address[:2]
        url = f"http://{host}:{port}/"
        print(f"live memory atlas: {url}")
        print(f"reading {db} on change; Ctrl-C to stop")
        if args.open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    out = write_graph(db, Path(args.out))
    graph = collect_graph(db)
    print(f"wrote {out}")
    print(f"nodes: {graph['stats']['nodes']} {graph['stats']['by_type']}")
    print(f"edges: {graph['stats']['edges']} {graph['stats']['by_kind']}")
    if args.open:
        webbrowser.open(out.resolve().as_uri())
    return 0


if __name__ == "__main__":
    sys.exit(main())
