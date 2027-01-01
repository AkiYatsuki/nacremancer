"""Experimental "living ecosystem" visual prototype for the memory atlas.

Reuses the real graph read by :mod:`scripts.visualize_memory` and renders a
separate, self-contained canvas prototype (no change to the production atlas or
to memory data). The output is deterministic for a given database snapshot.

Usage::

    uv run python scripts/visualize/visualize_memory_living.py
    uv run python scripts/visualize/visualize_memory_living.py --open
    uv run python scripts/visualize/visualize_memory_living.py --db data/memory/ani_memory.sqlite3 \
        --out tmp/memory_atlas_living.html
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from nacremancer.memory import default_db_path  # noqa: E402
from scripts.visualize.visualize_memory import collect_graph  # noqa: E402

_TEMPLATE_PATH = Path(__file__).with_name("memory_atlas_living.html")


def render_html(graph: dict[str, Any]) -> str:
    """Embed ``graph`` into the living-atlas template and return the HTML."""
    template = _TEMPLATE_PATH.read_text(encoding="utf-8")
    payload = json.dumps(graph, ensure_ascii=False).replace("<", "\\u003c")
    return template.replace("__MEMORY_DATA__", payload)


def write_graph(db: Path, out: Path) -> Path:
    """Write the living prototype for ``db`` to ``out`` and return ``out``."""
    graph = collect_graph(db)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(graph), encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(default_db_path()))
    parser.add_argument(
        "--out",
        default=str(Path("tmp") / "memory_atlas_living.html"),
        help="output HTML path (default: tmp/memory_atlas_living.html)",
    )
    parser.add_argument("--open", action="store_true", help="open in the browser")
    args = parser.parse_args()
    db = Path(args.db)
    if not db.exists():
        print(f"no database at {db}", file=sys.stderr)
        return 1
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
