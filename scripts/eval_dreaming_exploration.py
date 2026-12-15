"""Measure Dreaming Exploration divergence and grounding on real inputs.

The unit tests prove the pipeline and validation rules with a fake model; this
script asks the real model and reports evidence so the exploration prompt and
temperature can be judged instead of guessed.

For each case it seeds a throwaway ``Memory`` with existing memories, queues
new events, and runs the real ``Dreaming`` exploration stage. Conservative
consolidation is stubbed to ``{"knowledge": []}`` so the run isolates the
exploration task and cannot write Knowledge. Reported metrics:

* counts of Association / Hypothesis / Open Question kept per run;
* raw-vs-kept drop rate (invalid provenance, duplicates, malformed items);
* non-empty rate and distinct-text rate across repeated runs (divergence);
* grounding rate: every kept object cites at least one snapshot memory/event;
* Knowledge isolation: memory/evidence/version row deltas must be zero;
* hypothesis support/counter-evidence coverage;
* exploration call latency.

Run from the repo root::

    python scripts/eval_dreaming_exploration.py
    python scripts/eval_dreaming_exploration.py --temps 0.3,0.7,1.0 --runs 2
    python scripts/eval_dreaming_exploration.py --show-items --limit 2

Strictly diagnostic: every store is a temporary directory, never ``data/``.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ollama import chat as ollama_chat  # noqa: E402

from brain.memory import Memory  # noqa: E402
from brain.memory.dreaming import Dreaming, DreamingStore, ExperienceQueue  # noqa: E402
from brain.memory.dreaming.consolidation import _load_json_object  # noqa: E402
from config.models import LLM  # noqa: E402

CASES = [
    {
        "id": "latent_link",
        "focus": "cross-memory link between phone anxiety, mother, Kyoto, Japanese",
        "memories": [
            "User's mother lives in Kyoto.",
            "User feels anxious about phone calls.",
            "User is learning Japanese.",
            "User avoids scheduling appointments by phone.",
        ],
        "events": [
            "User said their mother keeps asking them to call a Kyoto clinic for her.",
        ],
    },
    {
        "id": "counter_evidence",
        "focus": "coffee dislike vs daily espresso habit; support and counter-evidence",
        "memories": [
            "User said they hate coffee.",
            "User drinks espresso every morning.",
            "User works late shifts.",
        ],
        "events": [
            "User said the new office has a free espresso machine and they use it daily.",
            "User mentioned they still dislike drip coffee.",
        ],
    },
    {
        "id": "sparse",
        "focus": "small material set; should not invent strong conclusions",
        "memories": ["User's favorite color is blue."],
        "events": ["User bought a blue notebook."],
    },
    {
        "id": "unrelated",
        "focus": "weakly related material; watch for hallucinated links",
        "memories": ["User adopted a cat named Miso."],
        "events": ["It rained heavily on Tuesday."],
    },
]


class _FakeConsolidationResponse:
    def __init__(self) -> None:
        self.message = SimpleNamespace(content='{"knowledge": []}')


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def _raw_items(raw: str) -> dict[str, list] | None:
    try:
        obj = _load_json_object(raw)
    except Exception:
        return None
    return {
        key: obj[key] if isinstance(obj.get(key), list) else []
        for key in ("associations", "hypotheses", "open_questions")
    }


def _is_grounded(store: DreamingStore, run_id: str) -> tuple[int, int]:
    """Return (grounded_count, total_count) for persisted exploration rows."""
    grounded = 0
    total = 0
    for association in store.associations_for_run(run_id):
        total += 1
        if association.source_memory_id and association.target_memory_id:
            grounded += 1
    for hypothesis in store.hypotheses_for_run(run_id):
        total += 1
        if (
            hypothesis.supporting_evidence_ids
            or hypothesis.contradicting_evidence_ids
            or hypothesis.related_memory_ids
        ):
            grounded += 1
    for question in store.open_questions_for_run(run_id):
        total += 1
        if question.related_memory_ids or question.related_evidence_ids:
            grounded += 1
    return grounded, total


def _run_once(case: dict, *, model: str, temperature: float, run_index: int) -> dict:
    raw_responses: list[str] = []
    latencies: list[float] = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "memory.sqlite3"
        memory = Memory(path)
        store = DreamingStore(path, clock=lambda: datetime.now(UTC))
        queue = ExperienceQueue(memory, clock=lambda: datetime.now(UTC))
        try:
            memory_ids = [
                memory.remember(content, with_whom="subj_user")
                for content in case["memories"]
            ]
            event_ids = [
                queue.enqueue(
                    content,
                    importance=2.0,
                    source_id=f"eval-{index}",
                    with_whom="subj_user",
                ).id
                for index, content in enumerate(case["events"])
            ]

            memory_before = _table_count(path, "memory_entries")
            evidence_before = _table_count(path, "evidence")
            versions_before = _table_count(path, "memory_versions")

            def chat_fn(**kwargs):
                prompt = kwargs["messages"][0]["content"]
                if "You consolidate Ani's long-term memory" in prompt:
                    return _FakeConsolidationResponse()
                started = time.monotonic()
                response = ollama_chat(**kwargs)
                latencies.append(time.monotonic() - started)
                raw_responses.append(response.message.content or "")
                return response

            run_id = f"eval-{case['id']}-{temperature}-{run_index}"
            with Dreaming(
                memory,
                chat_fn=chat_fn,
                model=model,
                exploration_temperature=temperature,
                exploration_max_tokens=800,
                clock=lambda: datetime.now(UTC),
                store=store,
            ) as dreaming:
                result = dreaming.run_once(run_id=run_id)

            associations = store.associations_for_run(run_id)
            hypotheses = store.hypotheses_for_run(run_id)
            questions = store.open_questions_for_run(run_id)

            memory_after = _table_count(path, "memory_entries")
            evidence_after = _table_count(path, "evidence")
            versions_after = _table_count(path, "memory_versions")

            raw = raw_responses[0] if raw_responses else ""
            raw_payload = _raw_items(raw)
            raw_counts = (
                {key: len(value) for key, value in raw_payload.items()}
                if raw_payload is not None
                else {"associations": 0, "hypotheses": 0, "open_questions": 0}
            )
            leaked_keys = _has_knowledge_key(raw)
            grounded, grounded_total = _is_grounded(store, run_id)

            return {
                "run_id": run_id,
                "ok": result.status == "completed",
                "error": None,
                "counts": {
                    "associations": len(associations),
                    "hypotheses": len(hypotheses),
                    "open_questions": len(questions),
                },
                "raw_counts": raw_counts,
                "associations": associations,
                "hypotheses": hypotheses,
                "open_questions": questions,
                "grounded": grounded,
                "grounded_total": grounded_total,
                "memory_delta": memory_after - memory_before,
                "evidence_delta": evidence_after - evidence_before,
                "versions_delta": versions_after - versions_before,
                "leaked_keys": leaked_keys,
                "latency": latencies[0] if latencies else 0.0,
                "input_ids": len(memory_ids) + len(event_ids),
                "raw_response": raw,
            }
        except Exception as exc:
            return {
                "run_id": f"eval-{case['id']}-{temperature}-{run_index}",
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "counts": {
                    "associations": 0,
                    "hypotheses": 0,
                    "open_questions": 0,
                },
                "raw_counts": {
                    "associations": 0,
                    "hypotheses": 0,
                    "open_questions": 0,
                },
                "associations": (),
                "hypotheses": (),
                "open_questions": (),
                "grounded": 0,
                "grounded_total": 0,
                "memory_delta": 0,
                "evidence_delta": 0,
                "versions_delta": 0,
                "leaked_keys": False,
                "latency": 0.0,
                "input_ids": 0,
                "raw_response": raw_responses[-1] if raw_responses else "",
            }
        finally:
            queue.close()
            store.close()
            memory.close()


def _table_count(path: Path, table: str) -> int:
    with sqlite3.connect(path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def _has_knowledge_key(raw: str) -> bool:
    try:
        obj = _load_json_object(raw)
    except Exception:
        return False
    return isinstance(obj, dict) and "knowledge" in obj


def _text_items(run: dict) -> list[str]:
    texts: list[str] = []
    for item in run["associations"]:
        texts.append(f"association:{_norm(item.description)}")
    for item in run["hypotheses"]:
        texts.append(f"hypothesis:{_norm(item.statement)}")
    for item in run["open_questions"]:
        texts.append(f"question:{_norm(item.question)}")
    return texts


def _summarize(runs: list[dict]) -> dict:
    ok_runs = [run for run in runs if run["ok"]]
    n = len(runs)
    ok_n = len(ok_runs)
    if not ok_runs:
        return {
            "ok_runs": 0,
            "total_runs": n,
            "errors": [run["error"] for run in runs if run["error"]],
        }

    total_kept = sum(sum(run["counts"].values()) for run in ok_runs)
    total_raw = sum(sum(run["raw_counts"].values()) for run in ok_runs)
    kept_by_type = {
        key: sum(run["counts"][key] for run in ok_runs)
        for key in ("associations", "hypotheses", "open_questions")
    }
    raw_by_type = {
        key: sum(run["raw_counts"][key] for run in ok_runs)
        for key in ("associations", "hypotheses", "open_questions")
    }
    nonempty = {
        key: sum(1 for run in ok_runs if run["counts"][key] > 0) for key in kept_by_type
    }
    all_texts: list[str] = []
    for run in ok_runs:
        all_texts.extend(_text_items(run))
    distinct = len(set(all_texts))
    grounded = sum(run["grounded"] for run in ok_runs)
    grounded_total = sum(run["grounded_total"] for run in ok_runs)
    hyp_support = sum(
        1
        for run in ok_runs
        for item in run["hypotheses"]
        if item.supporting_evidence_ids
    )
    hyp_counter = sum(
        1
        for run in ok_runs
        for item in run["hypotheses"]
        if item.contradicting_evidence_ids
    )
    latencies = [run["latency"] for run in ok_runs if run["latency"] > 0]
    return {
        "ok_runs": ok_n,
        "total_runs": n,
        "errors": [run["error"] for run in runs if run["error"]],
        "kept_by_type": kept_by_type,
        "raw_by_type": raw_by_type,
        "drop_rate": 1 - (total_kept / total_raw) if total_raw else 0.0,
        "nonempty": nonempty,
        "distinct_texts": distinct,
        "texts_total": len(all_texts),
        "unique_ratio": distinct / len(all_texts) if all_texts else 0.0,
        "avg_objects": total_kept / ok_n if ok_n else 0.0,
        "grounded": grounded,
        "grounded_total": grounded_total,
        "grounding_rate": grounded / grounded_total if grounded_total else 1.0,
        "memory_delta": sum(run["memory_delta"] for run in ok_runs),
        "evidence_delta": sum(run["evidence_delta"] for run in ok_runs),
        "versions_delta": sum(run["versions_delta"] for run in ok_runs),
        "leaked_keys": sum(1 for run in ok_runs if run["leaked_keys"]),
        "hyp_support": hyp_support,
        "hyp_counter": hyp_counter,
        "avg_latency": statistics.mean(latencies) if latencies else 0.0,
    }


def _print_items(run: dict, *, limit: int, show_raw: bool = False) -> None:
    if not run["ok"]:
        print(f"    ERROR: {run['error']}")
        if show_raw and run.get("raw_response"):
            print(f"    RAW: {run['raw_response'][:3000]}")
        return
    if show_raw and run.get("raw_response"):
        print(f"    RAW: {run['raw_response'][:3000]}")
    for item in run["associations"][:limit]:
        print(
            f"    A: {item.description} "
            f"[{item.source_memory_id[:8]}<->{item.target_memory_id[:8]}, "
            f"conf={item.confidence:.2f}, ev={len(item.evidence_event_ids)}]"
        )
    for item in run["hypotheses"][:limit]:
        print(
            f"    H: {item.statement} "
            f"[conf={item.confidence:.2f}, support={len(item.supporting_evidence_ids)}, "
            f"counter={len(item.contradicting_evidence_ids)}, "
            f"mem={len(item.related_memory_ids)}]"
        )
    for item in run["open_questions"][:limit]:
        print(
            f"    Q: {item.question} "
            f"[mem={len(item.related_memory_ids)}, ev={len(item.related_evidence_ids)}]"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=LLM)
    parser.add_argument("--temps", default="0.3,0.7,1.0")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--show-items", action="store_true")
    parser.add_argument(
        "--show-raw", action="store_true", help="show raw model output on failures"
    )
    parser.add_argument("--limit", type=int, default=4, help="items shown per run")
    parser.add_argument("--case", default="", help="only run one case id")
    args = parser.parse_args()

    temperatures = [float(value) for value in args.temps.split(",") if value.strip()]
    cases = [case for case in CASES if not args.case or case["id"] == args.case]
    if not cases:
        raise SystemExit(f"unknown case {args.case!r}")

    print(f"model={args.model} runs={args.runs} temps={temperatures}\n")
    header = (
        f"{'case':<16}{'temp':<7}{'ok':<5}{'A/H/Q':<11}{'raw':<11}{'drop':<7}"
        f"{'nonempty':<11}{'uniq':<8}{'ground':<8}{'leak':<6}{'lat(s)':<8}errors"
    )
    print(header)
    print("-" * len(header))

    all_runs: dict[str, list[dict]] = {}
    for case in cases:
        print(f"\n# {case['id']}: {case['focus']}")
        for temperature in temperatures:
            runs = [
                _run_once(
                    case,
                    model=args.model,
                    temperature=temperature,
                    run_index=index,
                )
                for index in range(args.runs)
            ]
            all_runs[f"{case['id']}@{temperature}"] = runs
            summary = _summarize(runs)
            if summary["ok_runs"] == 0:
                print(
                    f"{case['id']:<16}{temperature:<7}{0:<5}"
                    f"{'-':<11}{'-':<11}{'-':<7}{'-':<11}{'-':<8}{'-':<8}"
                    f"{'-':<6}{'-':<8}{summary.get('errors')}"
                )
                continue
            kept = summary["kept_by_type"]
            raw = summary["raw_by_type"]
            nonempty = summary["nonempty"]
            print(
                f"{case['id']:<16}{temperature:<7}"
                f"{summary['ok_runs']}/{summary['total_runs']:<3}"
                f"{kept['associations']}/{kept['hypotheses']}/{kept['open_questions']:<5}"
                f"{raw['associations']}/{raw['hypotheses']}/{raw['open_questions']:<5}"
                f"{summary['drop_rate']:<7.2f}"
                f"{nonempty['associations']}/{nonempty['hypotheses']}/{nonempty['open_questions']:<5}"
                f"{summary['unique_ratio']:<8.2f}"
                f"{summary['grounding_rate']:<8.2f}"
                f"{summary['leaked_keys']:<6}"
                f"{summary['avg_latency']:<8.1f}"
                f"{summary['errors'] or ''}"
            )
            print(
                f"    avg_objects={summary['avg_objects']:.2f} "
                f"mem_delta={summary['memory_delta']} "
                f"ev_delta={summary['evidence_delta']} "
                f"ver_delta={summary['versions_delta']} "
                f"hyp_support={summary['hyp_support']} "
                f"hyp_counter={summary['hyp_counter']} "
                f"distinct={summary['distinct_texts']}/{summary['texts_total']}"
            )
            if args.show_items or args.show_raw:
                for run in runs:
                    print(f"    -- run {run['run_id']}")
                    _print_items(run, limit=args.limit, show_raw=args.show_raw)

    print("\n== aggregate by temperature ==")
    for temperature in temperatures:
        keys = [key for key in all_runs if key.endswith(f"@{temperature}")]
        summaries = [_summarize(all_runs[key]) for key in keys]
        ok = [summary for summary in summaries if summary.get("ok_runs")]
        if not ok:
            continue
        kept = {
            key: sum(summary["kept_by_type"][key] for summary in ok)
            for key in ("associations", "hypotheses", "open_questions")
        }
        raw = {
            key: sum(summary["raw_by_type"][key] for summary in ok)
            for key in ("associations", "hypotheses", "open_questions")
        }
        total_kept = sum(kept.values())
        total_raw = sum(raw.values())
        grounded_total = sum(summary["grounded_total"] for summary in ok)
        grounded = sum(summary["grounded"] for summary in ok)
        print(
            f"temp={temperature:<4} A/H/Q={kept['associations']}/{kept['hypotheses']}/"
            f"{kept['open_questions']} raw={raw['associations']}/{raw['hypotheses']}/"
            f"{raw['open_questions']} drop_rate="
            f"{(1 - total_kept / total_raw) if total_raw else 0:.2f} "
            f"grounding={grounded / grounded_total if grounded_total else 1:.2f} "
            f"leaks={sum(summary['leaked_keys'] for summary in ok)} "
            f"avg_latency={statistics.mean([summary['avg_latency'] for summary in ok]):.1f}s"
        )


if __name__ == "__main__":
    main()
