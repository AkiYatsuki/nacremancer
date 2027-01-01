"""Measure the Relationship domain's latency cost (local + model prompt_eval).

Two questions this answers:

1. **Local cost** — rendering/committing a relationship is Python + sqlite only,
   with no MCP/tool call. Timings are microseconds-to-sub-millisecond.
2. **Context cost** — where the rendered relationship block is carried affects
   the KV prefix cache. ``stable_first_assistant`` keeps a fixed position, so
   the prompt stays append-only between relationship changes and only the tail
   is re-prefilled. Carrying it on the latest assistant (or the current user
   turn) changes the position/content every turn and re-prefills far more.

Run from the repo root::

    python scripts/eval/measure_relationship_prompt_eval.py
    python scripts/eval/measure_relationship_prompt_eval.py --model my-rocinante --turns 5

See ``doc/KnownPitfalls.md`` #1/#3/#8 for the method.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import ollama  # noqa: E402

from nacremancer.config import LLM  # noqa: E402
from nacremancer.relationship import Relationship, Subject  # noqa: E402
from nacremancer.relationship.render import (  # noqa: E402
    inject_relationship_context,
    relationship_context,
)
from nacremancer.session.history import append_user  # noqa: E402
from nacremancer.session.opening import load_persona  # noqa: E402

PERSONA = load_persona()
SEED = (
    PERSONA + "\n\n[Runtime Event: USER_CONNECTED]\nIt is now 23:40, deep night.\n"
    "The user has connected. Initiate a natural conversation."
)
USER_TURNS = [
    "hey, how's your night going?",
    "I've been working on a compiler all day.",
    "do you ever get tired of late nights?",
    "anyway, I should probably sleep soon.",
    "goodnight Ani.",
]


def _build_relationship() -> Relationship:
    rel = Relationship(
        Path(tempfile.mkdtemp()) / "persons",
        evidence_exists=lambda evidence_id: True,
    )
    rel.upsert_subject(Subject("subj_agent", "agent"))
    rel.upsert_subject(Subject("subj_user", "human"))
    rel.create_record("subj_agent", "subj_user")
    rel.apply_proposal(
        "subj_user",
        {
            "dimension_updates": {
                "familiarity": 0.5,
                "affinity": 0.4,
                "trust": 0.5,
                "comfort": 0.4,
            },
            "relationship_assessments": [
                {
                    "type_id": "friend",
                    "status": "active",
                    "basis": "behavioral_inference",
                    "confidence": 0.8,
                    "evidence_ids": ["e1"],
                }
            ],
            "evidence_ids": ["e1"],
        },
    )
    return rel


def _bench(fn, n: int) -> tuple[float, float, float]:
    samples = []
    for _ in range(n):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000)
    samples.sort()
    return (
        statistics.mean(samples),
        samples[len(samples) // 2],
        samples[int(len(samples) * 0.95)],
    )


def measure_local(rel: Relationship) -> None:
    print("=== local domain latency (no model) ===")
    print(f"{'call':<34} {'n':>5} {'mean':>9} {'median':>9} {'p95':>9}")
    cases = [
        ("get_record", 2000, lambda: rel.get_record("subj_user", "subj_agent")),
        (
            "render relationship_context",
            5000,
            lambda: relationship_context(
                rel, target_id="subj_user", owner_id="subj_agent"
            ),
        ),
        (
            "apply_proposal (dim bump)",
            500,
            lambda: rel.apply_proposal(
                "subj_user",
                {"dimension_updates": {"familiarity": 0.6}, "evidence_ids": ["e1"]},
            ),
        ),
        (
            "on_session_boundary (no-op)",
            500,
            lambda: rel.on_session_boundary(
                ["subj_user"], owner_id="subj_agent", interacted=True
            ),
        ),
    ]
    for name, n, fn in cases:
        mean, median, p95 = _bench(fn, n)
        print(f"{name:<34} {n:>5} {mean:>8.3f}ms {median:>8.3f}ms {p95:>8.3f}ms")


def _flush(client: ollama.Client, model: str) -> None:
    client.chat(
        model=model,
        messages=[
            {
                "role": "user",
                "content": f"IGNORE {time.time()} " + ("zebra " * 200),
            }
        ],
        options={"num_predict": 1, "num_ctx": 4096},
        keep_alive="30m",
    )


def measure_model(rel: Relationship, model: str, turns: int, num_predict: int) -> None:
    client = ollama.Client()
    try:
        client.list()
    except Exception:
        print("\nOllama is not reachable; skipping model measurement.")
        return

    client.chat(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        options={"num_predict": 1},
        keep_alive="30m",
    )

    def context() -> str:
        return relationship_context(rel, target_id="subj_user", owner_id="subj_agent")

    def run(layout: str) -> list[tuple[int, int | None, float]]:
        history = [
            {"role": "user", "content": SEED},
            {"role": "assistant", "content": "Hey. You're up late."},
        ]
        rows = []
        for index, text in enumerate(USER_TURNS[:turns]):
            if index == 2:  # one relationship change mid-conversation
                rel.apply_proposal(
                    "subj_user",
                    {"dimension_updates": {"familiarity": 0.9}, "evidence_ids": ["e1"]},
                )
            append_user(history, text)
            prompt = [dict(message) for message in history]
            block = context()
            if layout == "latest_assistant":
                user_index = max(
                    i for i, message in enumerate(prompt) if message["role"] == "user"
                )
                carrier = prompt[user_index - 1]
                carrier["content"] = f"{carrier['content']}\n\n{block}"
            elif layout == "stable_first_assistant":
                prompt = inject_relationship_context(prompt, block)
            elif layout == "current_user_tail":
                prompt[-1] = {
                    "role": "user",
                    "content": f"{prompt[-1]['content']}\n\n{block}",
                }
            response = client.chat(
                model=model,
                messages=prompt,
                options={
                    "num_predict": num_predict,
                    "temperature": 0.0,
                    "num_ctx": 4096,
                },
                keep_alive="30m",
            )
            history.append(
                {"role": "assistant", "content": response["message"]["content"]}
            )
            rows.append(
                (
                    index + 1,
                    response.get("prompt_eval_count"),
                    round(response.get("prompt_eval_duration", 0) / 1e9, 3),
                )
            )
        return rows

    print("\n=== model prompt_eval (warm, temperature=0) ===")
    for layout in (
        "baseline",
        "latest_assistant",
        "stable_first_assistant",
        "current_user_tail",
    ):
        _flush(client, model)
        rows = run(layout)
        print(f"\nlayout={layout}")
        print(f"{'turn':>4} {'prompt_eval_count':>18} {'eval_duration_s':>16}")
        for turn, count, duration in rows:
            print(f"{turn:>4} {count!s:>18} {duration:>16}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=LLM)
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--num-predict", type=int, default=16)
    args = parser.parse_args()

    rel = _build_relationship()
    measure_local(rel)
    measure_model(rel, args.model, args.turns, args.num_predict)


if __name__ == "__main__":
    main()
