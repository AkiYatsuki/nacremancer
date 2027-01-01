"""Backfill missing Topic/emoji labels on existing association nodes.

Facts already receive a topic when extracted, and new associations get one from
Dreaming, but associations created before the topic registry (or when the model
omitted the field) can have no topic at all. This script asks the configured
chat model to propose a topic label per untopiced association, reusing an
existing topic when it semantically fits or creating a new, more abstract one.
It never rewrites association content, confidence, or edges.

Dry run by default; ``--apply`` backs up the database first::

    python scripts/migrate/backfill_association_topics.py
    python scripts/migrate/backfill_association_topics.py --apply
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from nacremancer.memory import SQLite, default_db_path  # noqa: E402
from nacremancer.memory.dream_client import (  # noqa: E402
    SILICONFLOW_DEFAULT_MODEL,
    OpenAICompatChat,
    _load_env_value,
)
from nacremancer.memory.migrate_topics import backup_database  # noqa: E402
from nacremancer.memory.topics import assign_topic, split_topic_label  # noqa: E402
from nacremancer.config import DREAM_BACKEND, LLM  # noqa: E402

RESERVED_TOPICS = ("session_scene", "session_summary")


def _backup_path(db: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return db.with_name(f"{db.name}.assoc-topic-bak-{stamp}")


def _resolve_label(store: SQLite, label: str):
    split = split_topic_label(label)
    if split is None or split[0] in RESERVED_TOPICS:
        raise ValueError(f"invalid topic label: {label!r}")
    return assign_topic(store, label)


def _legacy_or_v2_rows(db: Path) -> tuple[list[dict[str, Any]], list[str]]:
    """Read pending associations and existing topic labels without migrating."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(nodes)").fetchall()
        }
        has_topics = bool(
            conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'topics'"
            ).fetchone()
        )
        v2 = "topic_id" in columns and has_topics
        if v2:
            rows = conn.execute(
                "SELECT id, content FROM nodes "
                "WHERE type = 'association' AND topic_id IS NULL "
                "ORDER BY created_at, id"
            ).fetchall()
            pending = [
                {"id": row["id"], "content": row["content"]}
                for row in rows
            ]
            labels: list[str] = []
            for topic in conn.execute(
                "SELECT name, emoji, normalized FROM topics "
                "ORDER BY normalized, id"
            ).fetchall():
                if topic["normalized"] in RESERVED_TOPICS:
                    continue
                display = " ".join(
                    part for part in (topic["emoji"], topic["name"]) if part
                )
                labels.append(display)
            source_rows = conn.execute(
                "SELECT e.target_id, n.id AS source_id, n.content, "
                "t.name AS topic_name, t.emoji AS topic_emoji "
                "FROM edges AS e "
                "JOIN nodes AS n ON n.id = e.source_id "
                "LEFT JOIN topics AS t ON t.id = n.topic_id "
                "ORDER BY e.created_at, e.source_id"
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT id, content FROM nodes "
                "WHERE type = 'association' "
                "AND (topic IS NULL OR TRIM(topic) = '') "
                "ORDER BY created_at, id"
            ).fetchall()
            pending = [{"id": row["id"], "content": row["content"]} for row in rows]
            labels = []
            for row in conn.execute(
                "SELECT DISTINCT topic FROM nodes "
                "WHERE topic IS NOT NULL AND TRIM(topic) != '' "
                "ORDER BY topic"
            ).fetchall():
                label = str(row["topic"]).strip()
                split = split_topic_label(label)
                if split is not None and split[0] not in RESERVED_TOPICS:
                    labels.append(label)
            source_rows = conn.execute(
                "SELECT e.target_id, n.id AS source_id, n.content, "
                "n.topic AS topic_name, NULL AS topic_emoji "
                "FROM edges AS e "
                "JOIN nodes AS n ON n.id = e.source_id "
                "ORDER BY e.created_at, e.source_id"
            ).fetchall()
    finally:
        conn.close()

    sources: dict[str, list[dict[str, Any]]] = {}
    for row in source_rows:
        sources.setdefault(row["target_id"], []).append(
            {
                "id": row["source_id"],
                "content": row["content"],
                "topic": " ".join(
                    part
                    for part in (row["topic_emoji"], row["topic_name"])
                    if part
                )
                or None,
            }
        )
    for item in pending:
        item["sources"] = sources.get(item["id"], [])
    return pending, labels


def build_topic_prompt(
    association: dict[str, Any], existing_labels: list[str]
) -> str:
    existing = "\n".join(f"- {label}" for label in existing_labels) or "(none)"
    sources = "\n".join(
        f"- {source['content']} (topic: {source['topic'] or 'none'})"
        for source in association["sources"]
    ) or "(none)"
    return (
        "You label association nodes in a memory graph with a topic.\n\n"
        "Give the association a short topic title prefixed with one fitting "
        'emoji, e.g. "🎸 music" or "🏠 family". Reuse an existing topic '
        "EXACTLY (same emoji and name) when it semantically fits; otherwise "
        "create a new, possibly more abstract topic — do not simply copy a "
        "source fact's topic. Keep the topic broad enough to group related "
        "associations.\n\n"
        f"Existing topics:\n{existing}\n\n"
        f"Association:\n{association['content']}\n\n"
        f"Source nodes:\n{sources}\n\n"
        'Output ONLY JSON: {"topic": "<emoji> <short title>"}'
    )


def _extract_json_object(raw: str) -> Any:
    text = (raw or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def build_chat(backend: str, model: str):
    if backend == "ollama":
        from ollama import chat

        return chat
    return OpenAICompatChat(
        base_url=os.environ.get(
            "SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"
        ),
        api_key=_load_env_value("SILICONFLOW_API_KEY"),
        model=model,
    )


def propose_topic(
    chat: Any,
    model: str,
    association: dict[str, Any],
    existing_labels: list[str],
) -> str:
    response = chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": build_topic_prompt(association, existing_labels),
            }
        ],
        options={"temperature": 0.0, "num_predict": 80},
    )
    payload = _extract_json_object(response.message.content)
    if not isinstance(payload, dict):
        raise ValueError("model reply must be a JSON object")
    label = payload.get("topic")
    if not isinstance(label, str) or not label.strip():
        raise ValueError("model reply has no topic")
    split = split_topic_label(label)
    if split is None or split[0] in RESERVED_TOPICS:
        raise ValueError(f"invalid topic label: {label!r}")
    return label.strip()


def backfill(
    db: Path,
    *,
    backend: str = DREAM_BACKEND,
    model: str | None = None,
    apply: bool = False,
    chat: Any = None,
) -> int:
    if model is None:
        model = LLM if backend == "ollama" else SILICONFLOW_DEFAULT_MODEL
    if not db.exists():
        print(f"no database at {db}", file=sys.stderr)
        return 1

    pending, existing_labels = _legacy_or_v2_rows(db)
    print(f"database: {db}")
    print(f"associations missing topic: {len(pending)}")
    if not pending:
        print("nothing to backfill")
        return 0

    if chat is None:
        chat = build_chat(backend, model)

    proposals: list[tuple[dict[str, Any], str]] = []
    for index, association in enumerate(pending, 1):
        label = propose_topic(chat, model, association, existing_labels)
        proposals.append((association, label))
        preview = " ".join(str(association["content"]).split())[:68]
        print(f"  {index}. {association['id'][:8]} -> {label!r} | {preview!r}")

    if not apply:
        print("\ndry run; pass --apply to write these topics")
        return 0

    backup_target = _backup_path(db)
    backup_database(db, backup_target)
    print(f"\nbackup: {backup_target}")

    store = SQLite(db)
    try:
        for association, label in proposals:
            topic = _resolve_label(store, label)
            if not store.set_node_topic(association["id"], topic.id):
                raise RuntimeError(
                    f"association disappeared during backfill: {association['id']}"
                )
            print(
                f"  wrote {association['id'][:8]} -> "
                f"{topic.display} ({topic.id[:8]})"
            )
    finally:
        store.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=str(default_db_path()))
    parser.add_argument(
        "--backend", choices=("ollama", "siliconflow"), default=DREAM_BACKEND
    )
    parser.add_argument(
        "--model",
        default=None,
        help="model name (default: LLM for ollama; DeepSeek flash for siliconflow)",
    )
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    return backfill(
        Path(args.db),
        backend=args.backend,
        model=args.model,
        apply=args.apply,
    )


if __name__ == "__main__":
    sys.exit(main())
