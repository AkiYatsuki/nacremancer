"""SQLite storage for the memory graph.

Two tables: ``nodes`` and ``edges``. Search is deliberately simple LIKE
matching shared by ``recall`` and dreaming; semantic retrieval can be added
later behind the same store.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from .models import Edge, Node

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
    id          TEXT PRIMARY KEY,
    type        TEXT NOT NULL,
    content     TEXT NOT NULL,
    topic       TEXT,
    keywords    TEXT NOT NULL DEFAULT '',
    with_whom   TEXT,
    happened_at TEXT,
    created_at  TEXT NOT NULL,
    confidence  REAL,
    updated_at  TEXT
);
CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(type);
CREATE INDEX IF NOT EXISTS idx_nodes_person ON nodes(with_whom, happened_at);
CREATE INDEX IF NOT EXISTS idx_nodes_topic ON nodes(topic);
CREATE INDEX IF NOT EXISTS idx_nodes_time ON nodes(created_at);

CREATE TABLE IF NOT EXISTS edges (
    source_id  TEXT NOT NULL,
    target_id  TEXT NOT NULL,
    kind       TEXT NOT NULL DEFAULT 'supports',
    created_at TEXT NOT NULL,
    PRIMARY KEY (source_id, target_id, kind),
    FOREIGN KEY (source_id) REFERENCES nodes(id) ON DELETE CASCADE,
    FOREIGN KEY (target_id) REFERENCES nodes(id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_node(row: sqlite3.Row) -> Node:
    keywords = tuple(k for k in (row["keywords"] or "").split() if k)
    return Node(
        id=row["id"],
        type=row["type"],
        content=row["content"],
        topic=row["topic"],
        keywords=keywords,
        with_whom=row["with_whom"],
        happened_at=row["happened_at"],
        created_at=row["created_at"],
        confidence=row["confidence"],
        updated_at=row["updated_at"],
    )


def _to_edge(row: sqlite3.Row) -> Edge:
    return Edge(
        source_id=row["source_id"],
        target_id=row["target_id"],
        kind=row["kind"],
        created_at=row["created_at"],
    )


class SQLite:
    """Small SQLite-backed node/edge store."""

    def __init__(self, path: str | Path, *, read_only: bool = False) -> None:
        self.path = Path(path)
        if read_only:
            if not self.path.exists():
                raise FileNotFoundError(self.path)
            self._conn = sqlite3.connect(
                f"file:{self.path}?mode=ro", uri=True, check_same_thread=False
            )
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(self.path, check_same_thread=False)
            self._conn.executescript(_SCHEMA)
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self._conn.commit()
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")

    def insert_node(self, node: Node) -> None:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO nodes (
                    id, type, content, topic, keywords, with_whom,
                    happened_at, created_at, confidence, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    node.id,
                    node.type,
                    node.content,
                    node.topic,
                    " ".join(node.keywords),
                    node.with_whom,
                    node.happened_at,
                    node.created_at,
                    node.confidence,
                    node.updated_at,
                ),
            )

    def insert_nodes(self, nodes: Iterable[Node]) -> None:
        """Insert several nodes in a single transaction."""
        rows = [
            (
                node.id,
                node.type,
                node.content,
                node.topic,
                " ".join(node.keywords),
                node.with_whom,
                node.happened_at,
                node.created_at,
                node.confidence,
                node.updated_at,
            )
            for node in nodes
        ]
        with self._conn:
            self._conn.executemany(
                """
                INSERT INTO nodes (
                    id, type, content, topic, keywords, with_whom,
                    happened_at, created_at, confidence, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def get_node(self, node_id: str) -> Node | None:
        row = self._conn.execute(
            "SELECT * FROM nodes WHERE id = ?", (node_id,)
        ).fetchone()
        return _to_node(row) if row else None

    def update_node(
        self,
        node_id: str,
        *,
        content: str | None = None,
        confidence: float | None = None,
        updated_at: str | None = None,
    ) -> Node | None:
        current = self.get_node(node_id)
        if current is None:
            return None
        with self._conn:
            self._conn.execute(
                """
                UPDATE nodes
                SET content = ?, confidence = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    content if content is not None else current.content,
                    confidence if confidence is not None else current.confidence,
                    updated_at or _now(),
                    node_id,
                ),
            )
        return self.get_node(node_id)

    def insert_edge(self, edge: Edge) -> bool:
        """Insert an edge; return False when the same edge already exists."""
        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT OR IGNORE INTO edges (source_id, target_id, kind, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (edge.source_id, edge.target_id, edge.kind, edge.created_at or _now()),
            )
        return cursor.rowcount > 0

    def list_edges(
        self, *, source_id: str | None = None, target_id: str | None = None
    ) -> list[Edge]:
        clauses: list[str] = []
        params: list[str] = []
        if source_id is not None:
            clauses.append("source_id = ?")
            params.append(source_id)
        if target_id is not None:
            clauses.append("target_id = ?")
            params.append(target_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM edges {where} ORDER BY created_at, source_id", params
        ).fetchall()
        return [_to_edge(row) for row in rows]

    def _filters(
        self,
        *,
        types: tuple[str, ...] | None,
        with_whom: str | None,
        topic: str | None,
    ) -> tuple[str, list[str]]:
        clauses: list[str] = []
        params: list[str] = []
        if types:
            clauses.append(f"type IN ({', '.join('?' for _ in types)})")
            params.extend(types)
        if with_whom is not None:
            clauses.append("with_whom = ?")
            params.append(with_whom)
        if topic is not None:
            clauses.append("topic = ?")
            params.append(topic)
        return (" AND ".join(clauses), params)

    def search_like(
        self,
        terms: list[str],
        *,
        types: tuple[str, ...] | None = None,
        with_whom: str | None = None,
        topic: str | None = None,
    ) -> list[Node]:
        """Return nodes matching any term in content/topic/keywords."""
        if not terms:
            return []
        filters, params = self._filters(types=types, with_whom=with_whom, topic=topic)
        term_clauses: list[str] = []
        for term in terms:
            pattern = f"%{term}%"
            term_clauses.append(
                "(content LIKE ? OR COALESCE(topic, '') LIKE ? OR keywords LIKE ?)"
            )
            params.extend([pattern, pattern, pattern])
        where = f"WHERE {' AND '.join(filter(None, [filters, '(' + ' OR '.join(term_clauses) + ')']))}"
        rows = self._conn.execute(f"SELECT * FROM nodes {where}", params).fetchall()
        return [_to_node(row) for row in rows]

    def recent(
        self,
        *,
        limit: int = 5,
        types: tuple[str, ...] | None = None,
        with_whom: str | None = None,
        topic: str | None = None,
    ) -> list[Node]:
        if limit <= 0:
            return []
        filters, params = self._filters(types=types, with_whom=with_whom, topic=topic)
        where = f"WHERE {filters}" if filters else ""
        params.append(limit)
        rows = self._conn.execute(
            f"""
            SELECT * FROM nodes {where}
            ORDER BY COALESCE(happened_at, created_at) DESC, created_at DESC, id
            LIMIT ?
            """,
            params,
        ).fetchall()
        return [_to_node(row) for row in rows]

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SQLite":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
