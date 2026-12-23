"""Tests for the memory graph HTML atlas script."""

from __future__ import annotations

import json
import re
import threading
import urllib.request
from pathlib import Path

from brain.memory import Edge, Node, SQLite
from scripts.visualize_memory import (
    collect_graph,
    make_server,
    render_html,
    write_graph,
)


def _seed_db(path: Path) -> None:
    store = SQLite(path)
    try:
        store.insert_nodes(
            [
                Node(
                    id="f1",
                    type="fact",
                    content="User plays guitar.",
                    topic="music",
                    keywords=("guitar", "music"),
                    with_whom="subj_user",
                    happened_at="2026-12-07T10:00:00+00:00",
                    created_at="2026-12-07T10:00:01+00:00",
                ),
                Node(
                    id="a1",
                    type="association",
                    content="Music is a steady anchor.",
                    confidence=0.7,
                    created_at="2026-12-09T10:00:00+00:00",
                ),
            ]
        )
        store.insert_edge(
            Edge(
                source_id="f1",
                target_id="a1",
                kind="supports",
                created_at="2026-12-09T10:00:01+00:00",
            )
        )
    finally:
        store.close()


def _embedded_json(html: str) -> dict:
    match = re.search(
        r'<script id="memory-data" type="application/json">(.*?)</script>',
        html,
        re.S,
    )
    assert match is not None
    return json.loads(match.group(1))


def test_collect_graph_reads_nodes_edges_and_stats(tmp_path: Path):
    db = tmp_path / "memory.sqlite3"
    _seed_db(db)

    graph = collect_graph(db)

    nodes = {node["id"]: node for node in graph["nodes"]}
    assert set(nodes) == {"f1", "a1"}
    assert nodes["f1"]["keywords"] == ["guitar", "music"]
    assert graph["edges"] == [
        {
            "source": "f1",
            "target": "a1",
            "kind": "supports",
            "created_at": "2026-12-09T10:00:01+00:00",
        }
    ]
    assert graph["stats"] == {
        "nodes": 2,
        "edges": 1,
        "by_type": {"fact": 1, "association": 1},
        "by_kind": {"supports": 1},
    }


def test_collect_graph_missing_tables_yields_empty_graph(tmp_path: Path):
    db = tmp_path / "empty.sqlite3"
    SQLite(db).close()

    graph = collect_graph(db)

    assert graph["nodes"] == []
    assert graph["edges"] == []
    assert graph["stats"]["nodes"] == 0


def test_render_html_embeds_graph_and_escapes_closing_tags():
    graph = {
        "generated_at": "2026-12-09T10:00:00+00:00",
        "database": "memory.sqlite3",
        "nodes": [
            {
                "id": "f1",
                "type": "fact",
                "content": "User wrote </script><b>x</b>.",
                "keywords": [],
                "topic": None,
                "with_whom": None,
                "happened_at": None,
                "created_at": "2026-12-09T10:00:00+00:00",
                "confidence": None,
                "updated_at": None,
            }
        ],
        "edges": [],
        "stats": {
            "nodes": 1,
            "edges": 0,
            "by_type": {"fact": 1},
            "by_kind": {},
        },
    }

    html = render_html(graph)

    assert html.lstrip().lower().startswith("<!doctype html>")
    assert "__MEMORY_DATA__" not in html
    assert _embedded_json(html) == graph


def test_write_graph_creates_parent_and_file(tmp_path: Path):
    db = tmp_path / "memory.sqlite3"
    _seed_db(db)
    out = tmp_path / "nested" / "graph.html"

    assert write_graph(db, out) == out
    assert out.exists()
    assert _embedded_json(out.read_text(encoding="utf-8"))["stats"]["nodes"] == 2


def test_live_server_reads_database_on_each_request(tmp_path: Path):
    db = tmp_path / "memory.sqlite3"
    _seed_db(db)
    server = make_server(db, "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        base = f"http://{host}:{port}"

        def get(path: str) -> bytes:
            with urllib.request.urlopen(base + path) as response:
                return response.read()

        graph = _embedded_json(get("/").decode("utf-8"))
        assert graph["stats"]["nodes"] == 2
        first_version = json.loads(get("/api/version"))["version"]
        assert first_version == graph["version"]

        store = SQLite(db)
        try:
            store.insert_node(
                Node(
                    id="f2",
                    type="fact",
                    content="User likes jazz.",
                    created_at="2026-12-10T10:00:00+00:00",
                )
            )
        finally:
            store.close()

        refreshed = _embedded_json(get("/").decode("utf-8"))
        assert refreshed["stats"]["nodes"] == 3
        second_version = json.loads(get("/api/version"))["version"]
        assert second_version != first_version
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
