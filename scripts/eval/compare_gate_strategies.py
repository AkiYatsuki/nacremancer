"""Compare gate strategies for the session *scene* update decision.

Four candidate gates, all on the same labelled dialogue set from
``scripts/eval/eval_session_notice.py``:

1. ``score``  - System One (kev) 0-4 score; threshold on the expected mean.
2. ``choice`` - System One (kev) two-way choice; threshold on P("changed")
                (the 0.8B argmax is biased toward "unchanged").
3. ``noul``   - System One (kev) noul question; threshold on P(true), which is
                closer to a confidence than the score mean (0 = certain no).
4. ``llm``    - the memory LLM (my-rocinante) with an Ani-specific,
                grounding-first prompt (few-shot), decides directly.

Pick on evidence, not intuition. Run from the repo root::

    python scripts/eval/compare_gate_strategies.py --only score
    python scripts/eval/compare_gate_strategies.py --only noul --runs 3 --show-misses
    python scripts/eval/compare_gate_strategies.py --only llm --runs 3 --show-misses

Strictly diagnostic: scores only, never writes to ``data/``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import ollama  # noqa: E402
from eval_session_notice import (  # noqa: E402
    SAMPLES,
    _build_context,
    _metrics,
    _report,
    _score,
    _sweep,
)
from ollama import (  # noqa: E402
    SystemOneChoiceAnswer,
    SystemOneNoulAnswer,
    systemone,
)

from nacremancer.system_one.notice import (  # noqa: E402
    SESSION_SCORE_THRESHOLD,
    Context,
    build_scene_prompt,
)
from nacremancer.config import LLM, SYSTEM_ONE_MODEL  # noqa: E402

CHOICE_CRITERIA = {
    "unchanged": "The scene is the same as before: same people, place and activity.",
    "changed": (
        "The scene changed: a new person joined or left, the place changed, "
        "or a new activity/task is now happening."
    ),
}

CHOICE_INSTRUCTIONS = (
    "Decide whether the CURRENT SCENE should be rewritten after the latest line. "
    "Choose 'changed' only when the dialogue states a concrete, present change: "
    "someone joined or left, the place changed, or a new activity/task started or "
    "ended. Choose 'unchanged' for moods, small talk, questions, or one-off topics "
    "that do not change where the conversation is happening now."
)

NOUL_CRITERIA = {
    "false": "The scene is unchanged: same people, place and activity.",
    "true": (
        "The scene changed: someone joined or left, the place changed, or a new "
        "activity/task is now happening."
    ),
}

NOUL_INSTRUCTIONS = (
    "Decide whether Ani's current scene should be rewritten after the latest line. "
    "Answer true only when the dialogue states a concrete, present change: someone "
    "joined or left, the place changed, or a new activity/task started or ended. "
    "Answer false for moods, small talk, questions, or one-off topics that do not "
    "change where the conversation is happening now."
)

# Ani-specific scene decisions come from ``build_scene_prompt`` in the runtime,
# so this eval and ``SessionState`` send exactly the same prompt.


def _choice_decision(context: Context, model: str, runs: int) -> float:
    """Mean P("changed") across runs; threshold this, not the argmax."""
    total = 0.0
    for _ in range(runs):
        response = systemone(
            model=model,
            state=context.state(),
            questions={
                "session": {
                    "type": "choice",
                    "instructions": CHOICE_INSTRUCTIONS,
                    "criteria": CHOICE_CRITERIA,
                }
            },
            keep_alive="30m",
        )
        answer = response.answers["session"]
        if not isinstance(answer, SystemOneChoiceAnswer):
            raise TypeError("expected a choice answer for session")
        total += float(answer.probabilities.get("changed", 0.0))
    return total / runs


def _noul_decision(context: Context, model: str, runs: int) -> float:
    """Mean noul value P(true) across runs (0 = certain no, 0.5 = unsure)."""
    total = 0.0
    for _ in range(runs):
        response = systemone(
            model=model,
            state=context.state(),
            questions={
                "session": {
                    "type": "noul",
                    "instructions": NOUL_INSTRUCTIONS,
                    "criteria": NOUL_CRITERIA,
                }
            },
            keep_alive="30m",
        )
        answer = response.answers["session"]
        if not isinstance(answer, SystemOneNoulAnswer):
            raise TypeError("expected a noul answer for session")
        total += float(answer.noul)
    return total / runs


def _llm_decision(context: Context, model: str, runs: int) -> float:
    """Fraction of runs that voted update=true (0..1).

    Uses the production ``build_scene_prompt`` so the eval cannot drift from
    what ``SessionState`` actually sends.
    """
    prompt = build_scene_prompt(context)
    votes = 0
    for _ in range(runs):
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={"temperature": 0.0, "num_predict": 40},
            keep_alive="30m",
        )
        try:
            votes += bool(json.loads(response.message.content).get("update"))
        except json.JSONDecodeError, AttributeError:
            pass
    return votes / runs


def _rows(samples: list[dict], scorer) -> list[dict]:
    return [
        {
            "id": s["id"],
            "category": s["category"],
            "expected": s["expected"],
            "score": scorer(s),
        }
        for s in samples
    ]


def _sweep_prob(rows: list[dict], label: str) -> None:
    print(f"\n=== {label} threshold sweep (best F1 first) ===")
    candidates = [round(0.05 * i, 2) for i in range(1, 20)]
    scored = [(t, _metrics(rows, t)) for t in candidates]
    scored.sort(key=lambda it: (it[1]["f1"], it[1]["accuracy"]), reverse=True)
    print(f"{'thresh':>7} {'prec':>6} {'recall':>7} {'f1':>6} {'acc':>6}  tp/fp/fn/tn")
    for t, m in scored[:6]:
        print(
            f"{t:>7.2f} {m['precision']:>6.2f} {m['recall']:>7.2f} "
            f"{m['f1']:>6.2f} {m['accuracy']:>6.2f}  "
            f"{m['tp']}/{m['fp']}/{m['fn']}/{m['tn']}"
        )


def _show_misses(rows: list[dict], threshold: float, label: str) -> None:
    print(f"\n[{label}] misses @ {threshold:.2f}:")
    for row in sorted(rows, key=lambda r: r["score"]):
        passed = row["score"] >= threshold
        if passed != row["expected"]:
            print(
                f"  {row['id']:<16} score={row['score']:.2f} expected={row['expected']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system-one-model", default=SYSTEM_ONE_MODEL)
    parser.add_argument("--llm-model", default=LLM)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--threshold", type=float, default=SESSION_SCORE_THRESHOLD)
    parser.add_argument(
        "--only", choices=["score", "choice", "noul", "llm", "all"], default="all"
    )
    parser.add_argument(
        "--context",
        choices=["minimal", "rich"],
        default="minimal",
        help="minimal: latest exchange only; rich: multi-round history + previous state",
    )
    parser.add_argument("--show-misses", action="store_true")
    args = parser.parse_args()

    print(
        f"context={args.context}  runs={args.runs}  "
        f"system_one={args.system_one_model}  llm={args.llm_model}"
    )

    if args.only in ("score", "all"):
        rows = _rows(
            SAMPLES,
            lambda s: _score(
                _build_context(s, args.context), args.system_one_model, runs=args.runs
            ),
        )
        _report(rows, args.threshold, show_samples=False)
        _sweep(rows)
        if args.show_misses:
            _show_misses(rows, args.threshold, "kev-score")

    if args.only in ("choice", "all"):
        rows = _rows(
            SAMPLES,
            lambda s: _choice_decision(
                _build_context(s, args.context), args.system_one_model, args.runs
            ),
        )
        _sweep_prob(rows, "kev-choice (P(changed))")
        if args.show_misses:
            _show_misses(rows, 0.5, "kev-choice")

    if args.only in ("noul", "all"):
        rows = _rows(
            SAMPLES,
            lambda s: _noul_decision(
                _build_context(s, args.context), args.system_one_model, args.runs
            ),
        )
        _sweep_prob(rows, "kev-noul (P(true))")
        if args.show_misses:
            _show_misses(rows, 0.5, "kev-noul")

    if args.only in ("llm", "all"):
        rows = _rows(
            SAMPLES,
            lambda s: _llm_decision(
                _build_context(s, args.context), args.llm_model, args.runs
            ),
        )
        _sweep_prob(rows, "llm-decision (update vote)")
        if args.show_misses:
            _show_misses(rows, 0.5, "llm-decision")


if __name__ == "__main__":
    main()
