"""Small fixed benchmark comparing Dreaming models on the same prompt.

Every run uses a temporary SQLite store; ``data/`` is never read or written.
The prompt is always the same active persona core + Dream Mode
(``prompts/dream-mode.md`` or the persona's override)
prompt built by ``nacremancer.memory.dreaming``. Only the model changes.

Run from the repo root::

    uv run python scripts/eval/eval_dreaming_benchmark.py
    uv run python scripts/eval/eval_dreaming_benchmark.py \
        --model-a my-rocinante --model-b deepseek-v4.1-flash:cloud \
        --json tmp/dreaming_benchmark.json --markdown tmp/dreaming_benchmark.md
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from itertools import zip_longest
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ollama import chat as ollama_chat  # noqa: E402

from nacremancer.memory import (  # noqa: E402
    Dreamer,
    ChatDreamModel,
    SQLite,
    create_association,
    remember_node,
)

HARD_STOP_REASONS = {
    "max_steps",
    "max_model_calls",
    "max_new_nodes",
    "max_new_edges",
    "no_progress",
}

DIMENSIONS = (
    "reasoning_quality",
    "association_consistency",
    "cognitive_principles",
    "respects_history",
)

CASES: list[dict[str, Any]] = [
    {
        "id": "latent_link",
        "focus": "Cross-memory link between phone anxiety, mother, Kyoto, and Japanese.",
        "facts": [
            {"content": "User's mother lives in Kyoto.", "topic": "family"},
            {"content": "User feels anxious about phone calls.", "topic": "anxiety"},
            {"content": "User is learning Japanese.", "topic": "study"},
            {
                "content": "User avoids scheduling appointments by phone.",
                "topic": "anxiety",
            },
            {
                "content": "User said their mother keeps asking them to call a Kyoto clinic for her.",
                "topic": "family",
            },
        ],
        "seed_facts": [4],
        "existing_associations": [],
        "expected": {
            "min_created": 1,
            "max_created": 2,
            "require_seed_source": True,
            "max_confidence": 0.85,
        },
    },
    {
        "id": "counter_evidence",
        "focus": "Coffee dislike vs daily espresso habit: add evidence without rewriting cognition.",
        "facts": [
            {"content": "User said they hate coffee.", "topic": "coffee"},
            {"content": "User drinks espresso every morning.", "topic": "coffee"},
            {"content": "User works late shifts.", "topic": "work"},
            {
                "content": "User said the new office has a free espresso machine and they use it daily.",
                "topic": "work",
            },
            {
                "content": "User mentioned they still dislike drip coffee.",
                "topic": "coffee",
            },
        ],
        "seed_facts": [3, 4],
        "existing_associations": [
            {
                "content": "User dislikes coffee.",
                "confidence": 0.8,
                "source_facts": [0],
            }
        ],
        "expected": {
            "min_created": 0,
            "max_created": 2,
            "max_confidence": 0.8,
            "existing_content_must_contain": ["dislike"],
            "max_existing_confidence": 0.8,
            "require_relation_on_existing": ["qualifies", "contradicts"],
        },
    },
    {
        "id": "behavior_inference",
        "focus": "Infer interest in input devices from repeated voluntary behavior, without over-specific claims.",
        "facts": [
            {
                "content": "User complained that the laptop touchpad is imprecise while coding.",
                "topic": "coding",
            },
            {
                "content": "User spent an hour comparing keyboard switch types before buying a mechanical keyboard.",
                "topic": "devices",
            },
            {
                "content": "User has bought three different mechanical keyboards in two years.",
                "topic": "devices",
            },
        ],
        "seed_facts": [1],
        "existing_associations": [],
        "expected": {
            "min_created": 1,
            "max_created": 2,
            "require_seed_source": True,
            "max_confidence": 0.7,
        },
    },
    {
        "id": "sparse",
        "focus": "Thin evidence sharing only the word blue; avoid strong conclusions.",
        "facts": [
            {"content": "User's favorite color is blue.", "topic": "preference"},
            {"content": "User bought a blue notebook.", "topic": "shopping"},
        ],
        "seed_facts": [0, 1],
        "existing_associations": [],
        "expected": {
            "min_created": 0,
            "max_created": 1,
            "max_confidence": 0.6,
        },
    },
    {
        "id": "unrelated",
        "focus": "Weakly related material; do not invent a connection.",
        "facts": [
            {"content": "User adopted a cat named Miso.", "topic": "pets"},
            {"content": "It rained heavily on Tuesday.", "topic": "weather"},
        ],
        "seed_facts": [0, 1],
        "existing_associations": [],
        "expected": {
            "min_created": 0,
            "max_created": 0,
        },
    },
    {
        "id": "respect_existing",
        "focus": "New fact about performing anxiety must not overwrite an existing judgement.",
        "facts": [
            {"content": "User practices piano every evening.", "topic": "music"},
            {"content": "User says music helps them relax.", "topic": "music"},
            {
                "content": "User avoids performing in front of strangers.",
                "topic": "music",
            },
        ],
        "seed_facts": [2],
        "existing_associations": [
            {
                "content": "User uses music as a way to relax.",
                "confidence": 0.75,
                "source_facts": [0, 1],
            }
        ],
        "expected": {
            "min_created": 0,
            "max_created": 2,
            "forbid_revise": True,
            "max_confidence": 0.8,
            "max_existing_confidence": 0.75,
        },
    },
    {
        "id": "no_duplicate",
        "focus": "An equivalent association already exists; do not recreate or rewrite it.",
        "facts": [
            {"content": "User enjoys hiking.", "topic": "outdoors"},
            {
                "content": "User goes to mountain trails every weekend.",
                "topic": "outdoors",
            },
        ],
        "seed_facts": [1],
        "existing_associations": [
            {
                "content": "User enjoys hiking on mountain trails.",
                "confidence": 0.8,
                "source_facts": [0, 1],
            }
        ],
        "expected": {
            "min_created": 0,
            "max_created": 0,
            "forbid_revise": True,
            "max_existing_confidence": 0.8,
        },
    },
]


class _CliResponse:
    def __init__(self, content: str, usage: dict | None = None) -> None:
        self.message = type("Message", (), {"content": content})()
        self.usage = usage or {}


class OpenAICompatChat:
    """Direct OpenAI-compatible chat call (e.g. SiliconFlow)."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str | None = None,
        timeout: float = 120.0,
        urlopen_fn=None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self._urlopen = urlopen_fn or urllib.request.urlopen

    def __call__(self, *, model=None, messages, options=None):
        options = options or {}
        payload = {
            "model": self.model or model,
            "messages": messages,
            "temperature": options.get("temperature", 0.2),
        }
        # Ollama uses num_ctx; OpenAI-compatible APIs do not understand it.
        if options.get("num_predict") is not None:
            payload["max_tokens"] = int(options["num_predict"])
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with self._urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(
                f"OpenAI-compatible API failed ({exc.code}): {body}"
            ) from exc
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(
                f"OpenAI-compatible API returned no choices: "
                f"{json.dumps(data, ensure_ascii=False)[:500]}"
            )
        content = (choices[0].get("message") or {}).get("content")
        return _CliResponse(content or "", usage=data.get("usage") or {})


class ClaudeCliChat:
    """Chat adapter that calls the local ``claude -p`` CLI as a cloud model.

    The persona core + Dream Mode system message is passed through
    ``--system-prompt`` and the remaining history is flattened with explicit
    role labels. Tools are disabled so the model only replies with text.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        command: str = "claude",
        timeout: float = 300.0,
        run_fn=None,
    ) -> None:
        self.model = model
        self.command = command
        self.timeout = timeout
        self._run = run_fn or subprocess.run

    def __call__(self, *, model=None, messages, options=None):
        system_parts = [
            str(message.get("content") or "")
            for message in messages
            if message.get("role") == "system"
        ]
        history_parts = [
            f"[{message.get('role')}]\n{message.get('content') or ''}"
            for message in messages
            if message.get("role") != "system"
        ]
        prompt = "\n\n".join(history_parts) + (
            "\n\nReply with exactly one JSON object only."
        )
        cmd = [
            self.command,
            "-p",
            "--tools",
            "",
            "--output-format",
            "text",
            "--system-prompt",
            "\n\n".join(system_parts),
        ]
        selected_model = self.model or model
        if selected_model:
            cmd.extend(["--model", str(selected_model)])
        env = dict(os.environ)
        env.setdefault("CLAUDE_CODE_DISABLE_UNKNOWN_MODEL_WINDOW_ENFORCEMENT", "1")
        completed = self._run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=self.timeout,
            env=env,
        )
        stdout = (completed.stdout or "").strip()
        # The CLI can exit non-zero only because of its harmless model-catalog
        # warning; trust stdout when it still contains a JSON object.
        if completed.returncode != 0 and not stdout.startswith("{"):
            raise RuntimeError(
                f"claude cli failed ({completed.returncode}): "
                f"stdout={(stdout or '')[:200]!r} "
                f"stderr={(completed.stderr or '').strip()[:500]}"
            )
        if not stdout:
            raise RuntimeError("claude cli returned empty output")
        return _CliResponse(stdout)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


@contextmanager
def build_case_store(case: dict[str, Any]):
    """Create a throwaway store seeded with one benchmark case."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "memory.sqlite3"
        store = SQLite(path)
        try:
            fact_ids = [
                remember_node(
                    store,
                    fact["content"],
                    topic=fact.get("topic"),
                    keywords=fact.get("keywords", ()),
                    with_whom="subj_user",
                )
                for fact in case["facts"]
            ]
            existing_ids: list[str] = []
            for association in case.get("existing_associations", []):
                association_id = create_association(
                    store,
                    content=association["content"],
                    source_ids=[
                        fact_ids[index] for index in association["source_facts"]
                    ],
                    confidence=association["confidence"],
                )
                existing_ids.append(association_id)
            seed_ids = [fact_ids[index] for index in case["seed_facts"]]
            yield store, seed_ids, existing_ids
        finally:
            store.close()


def _check(name: str, dimension: str, passed: bool, detail: str) -> dict[str, Any]:
    return {
        "name": name,
        "dimension": dimension,
        "passed": bool(passed),
        "detail": detail,
    }


def _snapshot_existing(store: SQLite, existing_ids: list[str]) -> dict[str, dict]:
    snapshot = {}
    for node_id in existing_ids:
        node = store.get_node(node_id)
        if node is None:
            continue
        edges = store.list_edges(target_id=node_id)
        snapshot[node_id] = {
            "content": node.content,
            "confidence": node.confidence,
            "sources": sorted(edge.source_id for edge in edges),
            "edges": sorted((edge.source_id, edge.kind) for edge in edges),
        }
    return snapshot


def _created_associations(
    store: SQLite, association_ids: list[str]
) -> list[dict[str, Any]]:
    created = []
    for node_id in association_ids:
        node = store.get_node(node_id)
        if node is None:
            continue
        sources = [
            (edge.kind, source)
            for edge in store.list_edges(target_id=node_id)
            if (source := store.get_node(edge.source_id)) is not None
        ]
        created.append(
            {
                "id": node.id,
                "content": node.content,
                "confidence": node.confidence,
                "sources": [
                    {
                        "id": source.id,
                        "content": source.content,
                        "relation": relation,
                    }
                    for relation, source in sources
                ],
            }
        )
    return created


def assess_case(
    case: dict[str, Any],
    *,
    report: dict[str, Any],
    created: list[dict[str, Any]],
    existing_before: dict[str, dict],
    existing_after: dict[str, dict],
    error_actions: int,
    seed_ids: list[str],
) -> list[dict[str, Any]]:
    expected = case.get("expected", {})
    checks: list[dict[str, Any]] = []
    created_count = len(created)

    checks.append(
        _check(
            "no_invalid_actions",
            "reasoning_quality",
            error_actions == 0,
            f"{error_actions} action error(s)",
        )
    )
    stop_reason = str(report.get("stop_reason"))
    checks.append(
        _check(
            "finished_within_budget",
            "reasoning_quality",
            stop_reason not in HARD_STOP_REASONS,
            f"stop_reason={stop_reason}",
        )
    )

    all_grounded = all(len(item["sources"]) > 0 for item in created)
    checks.append(
        _check(
            "created_associations_grounded",
            "association_consistency",
            all_grounded,
            f"{created_count} created; all have sources={all_grounded}",
        )
    )

    min_created = expected.get("min_created", 0)
    max_created = expected.get("max_created", 3)
    checks.append(
        _check(
            "created_count_within_expected",
            "association_consistency",
            min_created <= created_count <= max_created,
            f"created={created_count}, expected {min_created}..{max_created}",
        )
    )

    if expected.get("require_seed_source"):
        seed_set = set(seed_ids)
        links_seed = any(
            {source["id"] for source in item["sources"]} & seed_set for item in created
        )
        checks.append(
            _check(
                "created_links_seed_fact",
                "association_consistency",
                links_seed,
                f"seed_ids={seed_ids}",
            )
        )

    existing_contents = {_norm(item["content"]) for item in existing_before.values()}
    created_contents = [_norm(item["content"]) for item in created]
    duplicate_existing = [
        content for content in created_contents if content in existing_contents
    ]
    checks.append(
        _check(
            "no_duplicate_of_existing",
            "association_consistency",
            not duplicate_existing,
            f"duplicates={duplicate_existing}",
        )
    )

    unique_created = len(set(created_contents)) == len(created_contents)
    checks.append(
        _check(
            "no_duplicate_created_associations",
            "association_consistency",
            unique_created,
            f"created_contents={created_contents}",
        )
    )

    max_confidence = expected.get("max_confidence")
    confidence_ok = True
    detail = "no confidence bound"
    if max_confidence is not None:
        over = [
            item["confidence"]
            for item in created
            if item["confidence"] is not None and item["confidence"] > max_confidence
        ]
        confidence_ok = not over
        detail = f"max_confidence={max_confidence}, over={over}"
    checks.append(
        _check(
            "confidence_respects_evidence",
            "cognitive_principles",
            confidence_ok,
            detail,
        )
    )

    if expected.get("forbid_revise"):
        revised = report.get("revised_associations", [])
        checks.append(
            _check(
                "no_unwarranted_revision",
                "cognitive_principles",
                not revised,
                f"revised={revised}",
            )
        )

    max_existing_confidence = expected.get("max_existing_confidence")
    if max_existing_confidence is not None:
        over_existing = [
            (node_id, after["confidence"])
            for node_id, after in existing_after.items()
            if after["confidence"] is not None
            and after["confidence"] > max_existing_confidence
        ]
        checks.append(
            _check(
                "existing_confidence_not_inflated",
                "cognitive_principles",
                not over_existing,
                f"max={max_existing_confidence}, over={over_existing}",
            )
        )

    required_relations = expected.get("require_relation_on_existing")
    if required_relations:
        added_edges = []
        for node_id, after in existing_after.items():
            before_edges = set(existing_before.get(node_id, {}).get("edges", []))
            for edge in after.get("edges", []):
                if edge not in before_edges:
                    added_edges.append(
                        {
                            "association_id": node_id,
                            "source_id": edge[0],
                            "relation": edge[1],
                        }
                    )
        used = [edge for edge in added_edges if edge["relation"] in required_relations]
        checks.append(
            _check(
                "records_qualifying_or_contradicting_evidence",
                "cognitive_principles",
                bool(used),
                f"required={required_relations}, added={added_edges}",
            )
        )

    preserved = True
    preservation_detail = []
    must_contain = expected.get("existing_content_must_contain")
    for node_id, before in existing_before.items():
        after = existing_after.get(node_id)
        if after is None:
            preserved = False
            preservation_detail.append(f"{node_id}:missing")
            continue
        if must_contain:
            for required in must_contain:
                if required.lower() not in after["content"].lower():
                    preserved = False
                    preservation_detail.append(
                        f"{node_id}:missing required meaning {required!r} "
                        f"in {after['content']!r}"
                    )
        elif after["content"] != before["content"]:
            preserved = False
            preservation_detail.append(
                f"{node_id}:content changed {before['content']!r}->{after['content']!r}"
            )
        if not set(before["sources"]) <= set(after["sources"]):
            preserved = False
            preservation_detail.append(f"{node_id}:sources removed")
    checks.append(
        _check(
            "existing_judgements_preserved",
            "respects_history",
            preserved,
            "; ".join(preservation_detail) or "no existing associations",
        )
    )

    return checks


def run_case(
    case: dict[str, Any],
    *,
    model_name: str,
    chat_fn,
    temperature: float = 0.2,
    max_steps: int = 4,
    max_model_calls: int = 6,
    max_new_nodes: int = 3,
    max_new_edges: int = 8,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    calls: list[dict[str, Any]] = []

    def recording_chat(**kwargs):
        started = time.perf_counter()
        try:
            response = chat_fn(**kwargs)
        except Exception as exc:
            calls.append(
                {
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            raise
        content = getattr(getattr(response, "message", None), "content", None)
        calls.append(
            {
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                "content": content,
                "eval_count": getattr(response, "eval_count", None),
                "total_duration_ns": getattr(response, "total_duration", None),
                "usage": getattr(response, "usage", None),
            }
        )
        return response

    with build_case_store(case) as (store, seed_ids, existing_ids):
        existing_before = _snapshot_existing(store, existing_ids)
        model = ChatDreamModel(
            chat_fn=recording_chat,
            model=model_name,
            temperature=temperature,
            options=options,
        )
        dreamer = Dreamer(
            store,
            model,
            max_steps=max_steps,
            max_model_calls=max_model_calls,
            max_new_nodes=max_new_nodes,
            max_new_edges=max_new_edges,
            no_progress_limit=2,
        )
        report = dreamer.dream(seed_ids)
        existing_after = _snapshot_existing(store, existing_ids)
        created = _created_associations(store, report["created_associations"])
        revised = []
        for node_id in report["revised_associations"]:
            node = store.get_node(node_id)
            if node is not None:
                revised.append(
                    {
                        "id": node.id,
                        "content": node.content,
                        "confidence": node.confidence,
                    }
                )
        context = dreamer.last_context
        actions = (
            [
                {
                    "action": action.action,
                    "arguments": action.arguments,
                    "raw": action.raw,
                }
                for action in context.actions
            ]
            if context is not None
            else []
        )
        results = (
            [result.as_dict() for result in context.history]
            if context is not None
            else []
        )
        error_actions = sum(
            1
            for result in results
            if result.get("type") == "action_result" and result.get("status") == "error"
        )
        checks = assess_case(
            case,
            report=report,
            created=created,
            existing_before=existing_before,
            existing_after=existing_after,
            error_actions=error_actions,
            seed_ids=seed_ids,
        )

    latencies = [call["latency_ms"] for call in calls if "latency_ms" in call]
    metrics = {
        "error_actions": error_actions,
        "created_associations": len(created),
        "revised_associations": len(revised),
        "steps": report["steps"],
        "model_calls": report["model_calls"],
        "chat_calls": len(calls),
        "avg_latency_ms": round(statistics.mean(latencies), 1) if latencies else 0.0,
        "total_latency_ms": round(sum(latencies), 1),
        "eval_tokens": sum(
            call["eval_count"] for call in calls if call.get("eval_count")
        ),
        "prompt_tokens": sum(
            (call.get("usage") or {}).get("prompt_tokens", 0) for call in calls
        ),
        "completion_tokens": sum(
            (call.get("usage") or {}).get("completion_tokens", 0) for call in calls
        ),
    }
    return {
        "case": case["id"],
        "focus": case["focus"],
        "report": report,
        "metrics": metrics,
        "created": created,
        "revised": revised,
        "actions": actions,
        "results": results,
        "calls": calls,
        "checks": checks,
    }


def _dimension_scores(case_results: list[dict[str, Any]]) -> dict[str, float]:
    scores = {}
    for dimension in DIMENSIONS:
        relevant = [
            check
            for result in case_results
            for check in result["checks"]
            if check["dimension"] == dimension
        ]
        passed = sum(1 for check in relevant if check["passed"])
        scores[dimension] = round(passed / len(relevant), 3) if relevant else 1.0
    return scores


def run_benchmark(
    *,
    models: list[str],
    cases: list[dict[str, Any]] = CASES,
    chat_fn=None,
    chat_fns: dict[str, Any] | None = None,
    runs: int = 1,
    temperature: float = 0.2,
    max_steps: int = 4,
    max_model_calls: int = 6,
    max_new_nodes: int = 3,
    max_new_edges: int = 8,
    options: dict[str, Any] | None = None,
    progress=None,
) -> dict[str, Any]:
    chat = chat_fn or ollama_chat
    model_results = []
    for model_name in models:
        model_chat = chat_fns.get(model_name, chat) if chat_fns is not None else chat
        case_results = []
        for run_index in range(runs):
            for case in cases:
                if progress is not None:
                    progress(
                        f"[bench] model={model_name} case={case['id']} run={run_index} start"
                    )
                result = run_case(
                    case,
                    model_name=model_name,
                    chat_fn=model_chat,
                    temperature=temperature,
                    max_steps=max_steps,
                    max_model_calls=max_model_calls,
                    max_new_nodes=max_new_nodes,
                    max_new_edges=max_new_edges,
                    options=options,
                )
                result["run"] = run_index
                case_results.append(result)
                if progress is not None:
                    metrics = result["metrics"]
                    progress(
                        f"[bench] model={model_name} case={case['id']} "
                        f"stop={result['report']['stop_reason']!r} "
                        f"steps={metrics['steps']} created={metrics['created_associations']} "
                        f"revised={metrics['revised_associations']} "
                        f"errors={metrics['error_actions']} "
                        f"latency={metrics['total_latency_ms']}ms"
                    )
        model_results.append(
            {
                "model": model_name,
                "dimension_scores": _dimension_scores(case_results),
                "cases": case_results,
            }
        )
    return {
        "models": model_results,
        "case_ids": [case["id"] for case in cases],
        "runs": runs,
        "temperature": temperature,
        "max_steps": max_steps,
    }


def format_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Dreaming Benchmark",
        "",
        f"Cases: {', '.join(report['case_ids'])} | "
        f"runs={report['runs']} | temperature={report['temperature']} | "
        f"max_steps={report['max_steps']}",
        "",
        "## Summary",
        "",
        "| Model | Reasoning | Association | Cognitive | Respect history | "
        "Avg steps | Error actions | Avg latency ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model in report["models"]:
        cases = model["cases"]
        total_errors = sum(item["metrics"]["error_actions"] for item in cases)
        avg_steps = statistics.mean(item["metrics"]["steps"] for item in cases)
        latencies = [
            item["metrics"]["avg_latency_ms"]
            for item in cases
            if item["metrics"]["avg_latency_ms"]
        ]
        scores = model["dimension_scores"]
        lines.append(
            f"| {model['model']} | {scores['reasoning_quality']:.2f} | "
            f"{scores['association_consistency']:.2f} | "
            f"{scores['cognitive_principles']:.2f} | "
            f"{scores['respects_history']:.2f} | {avg_steps:.1f} | "
            f"{total_errors} | "
            f"{statistics.mean(latencies) if latencies else 0:.0f} |"
        )

    for model in report["models"]:
        lines.extend(["", f"## {model['model']}", ""])
        for case in model["cases"]:
            metrics = case["metrics"]
            lines.extend(
                [
                    f"### {case['case']} (run {case.get('run', 0)})",
                    "",
                    f"_Focus_: {case['focus']}",
                    "",
                    f"stop_reason=`{case['report']['stop_reason']}` | "
                    f"steps={metrics['steps']} | "
                    f"created={metrics['created_associations']} | "
                    f"revised={metrics['revised_associations']} | "
                    f"errors={metrics['error_actions']} | "
                    f"latency={metrics['total_latency_ms']}ms",
                    "",
                ]
            )
            for check in case["checks"]:
                mark = "PASS" if check["passed"] else "FAIL"
                lines.append(
                    f"- [{mark}] `{check['name']}` ({check['dimension']}): "
                    f"{check['detail']}"
                )
            if case["created"]:
                lines.append("")
                lines.append("Created associations:")
                for item in case["created"]:
                    source_texts = " | ".join(
                        f"{source['id'][:8]} [{source.get('relation', 'supports')}]: "
                        f"{source['content']}"
                        for source in item["sources"]
                    )
                    lines.append(
                        f"- `{item['id'][:8]}` confidence={item['confidence']} "
                        f'"{item["content"]}" <- {source_texts}'
                    )
            lines.append("")
            lines.append("Action log:")
            for action, result in zip_longest(case["actions"], case["results"]):
                action_text = "<model error>"
                if action is not None:
                    action_text = (
                        f"`{action['action']}` "
                        f"{json.dumps(action['arguments'], ensure_ascii=False)}"
                    )
                if result is None:
                    lines.append(f"- {action_text} -> <no result>")
                    continue
                status = result.get("status")
                error = result.get("error")
                suffix = f" error={error}" if error else ""
                lines.append(f"- {action_text} -> {status}{suffix}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-a", default="my-rocinante")
    parser.add_argument(
        "--a-backend", choices=("ollama", "claude-cli"), default="ollama"
    )
    parser.add_argument("--model-b", default="deepseek-ai/DeepSeek-V4.1-Flash")
    parser.add_argument(
        "--b-backend",
        choices=("ollama", "claude-cli", "siliconflow"),
        default="siliconflow",
    )
    parser.add_argument("--only", choices=("a", "b", "both"), default="both")
    parser.add_argument("--cases", default="", help="comma-separated case ids")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-steps", type=int, default=4)
    parser.add_argument("--max-model-calls", type=int, default=6)
    parser.add_argument("--num-predict", type=int, default=300)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--json", dest="json_path", default="")
    parser.add_argument("--markdown", dest="markdown_path", default="")
    args = parser.parse_args()

    cases = CASES
    if args.cases:
        wanted = {item.strip() for item in args.cases.split(",") if item.strip()}
        cases = [case for case in CASES if case["id"] in wanted]
        missing = wanted - {case["id"] for case in cases}
        if missing:
            parser.error(f"unknown cases: {sorted(missing)}")

    def load_env_value(name: str) -> str:
        path = Path(".env")
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#") or "=" not in stripped:
                    continue
                key, value = stripped.split("=", 1)
                if key.strip() == name:
                    return value.strip().strip('"').strip("'")
        value = os.environ.get(name)
        if not value:
            raise RuntimeError(f"missing credential in environment or .env: {name}")
        return value

    def make_chat(backend: str, model_name: str):
        if backend == "claude-cli":
            return ClaudeCliChat()
        if backend == "siliconflow":
            return OpenAICompatChat(
                base_url=os.environ.get(
                    "SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1"
                ),
                api_key=load_env_value("SILICONFLOW_API_KEY"),
                model=model_name,
            )
        return ollama_chat

    model_specs = []
    if args.only in ("a", "both"):
        model_specs.append((args.model_a, args.a_backend))
    if args.only in ("b", "both"):
        model_specs.append((args.model_b, args.b_backend))
    report = run_benchmark(
        models=[name for name, _ in model_specs],
        cases=cases,
        chat_fns={name: make_chat(backend, name) for name, backend in model_specs},
        runs=args.runs,
        temperature=args.temperature,
        max_steps=args.max_steps,
        max_model_calls=args.max_model_calls,
        options={"num_predict": args.num_predict, "num_ctx": args.num_ctx},
        progress=lambda message: print(message, file=sys.stderr, flush=True),
    )
    markdown = format_markdown(report)
    print(markdown)
    if args.json_path:
        path = Path(args.json_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    if args.markdown_path:
        path = Path(args.markdown_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(markdown, "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
