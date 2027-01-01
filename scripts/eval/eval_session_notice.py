"""Evaluate the notice gate that decides whether the session *scene* changed.

The companion cycle asks a System One score question (0-4) before
``SessionState.update`` rewrites the scene snapshot. This script pins that
decision against a small labelled set of dialogues and reports precision /
recall so we can check whether the shared ``STATE_SCORE_THRESHOLD`` (tuned for
memory) also serves the session state, or whether session needs its own
threshold.

It reuses ``build_score_question`` from the runtime, so the prompt here cannot
drift from the one ``notice`` actually sends.

Run from the repo root::

    python scripts/eval/eval_session_notice.py
    python scripts/eval/eval_session_notice.py --runs 3 --sweep
    python scripts/eval/eval_session_notice.py --context rich --show-samples

The ``--context`` flag selects what the gate sees: ``minimal`` (latest exchange
only, the old behaviour) or ``rich`` (the last few rounds plus the previous
scene/relationship render). Comparing the two shows whether multi-round
context actually helps rather than assuming it does.

The script is strictly diagnostic: it only scores, never writes to ``data/``.
"""

from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ollama import SystemOneScoreAnswer, systemone  # noqa: E402

from nacremancer.system_one.notice import (  # noqa: E402
    SESSION_SCORE_THRESHOLD,
    Context,
    SessionState,
    build_score_question,
)
from nacremancer.config import SYSTEM_ONE_MODEL  # noqa: E402

SCENE = "The companion, talking with the user late at night."

# expected=True means the scene should be rewritten. Categories are only for
# reading the report; the metric treats every row as a binary decision.
SAMPLES = [
    # -- scene should change ----------------------------------------------
    {
        "id": "third_person_join",
        "expected": True,
        "category": "participant",
        "dialogue": {
            "User": "oh, my friend Ken just showed up",
            "Assistant": "hi Ken!",
        },
    },
    {
        "id": "third_person_leave",
        "expected": True,
        "category": "participant",
        "dialogue": {"User": "Ken just left", "Assistant": "just us now."},
    },
    {
        "id": "mom_joins",
        "expected": True,
        "category": "participant",
        "dialogue": {"User": "my mom is here too", "Assistant": "hi mom."},
    },
    {
        "id": "move_kitchen",
        "expected": True,
        "category": "place",
        "dialogue": {"User": "let's move to the kitchen", "Assistant": "okay, coming."},
    },
    {
        "id": "at_cafe",
        "expected": True,
        "category": "place",
        "dialogue": {"User": "we're at the cafe now, it's loud", "Assistant": "cozy?"},
    },
    {
        "id": "bedroom",
        "expected": True,
        "category": "place",
        "dialogue": {"User": "I'm in bed now", "Assistant": "comfy?"},
    },
    {
        "id": "outside_walk",
        "expected": True,
        "category": "place",
        "dialogue": {"User": "I'm going for a walk", "Assistant": "take me along."},
    },
    {
        "id": "start_debugging",
        "expected": True,
        "category": "task",
        "dialogue": {
            "User": "alright, let's start debugging the parser",
            "Assistant": "let's do it.",
        },
    },
    {
        "id": "play_chess",
        "expected": True,
        "category": "task",
        "dialogue": {"User": "want to play a round of chess?", "Assistant": "you're on."},
    },
    {
        "id": "movie_start",
        "expected": True,
        "category": "task",
        "dialogue": {"User": "okay, the movie's starting", "Assistant": "shh, I'm watching."},
    },
    {
        "id": "back_to_compiler",
        "expected": True,
        "category": "task",
        "dialogue": {
            "User": "okay, let's work on the compiler again",
            "Assistant": "back to it.",
        },
    },
    {
        "id": "studying",
        "expected": True,
        "category": "task",
        "dialogue": {
            "User": "switching to studying for my exam now",
            "Assistant": "good luck.",
        },
    },
    {
        "id": "cooking",
        "expected": True,
        "category": "activity",
        "dialogue": {
            "User": "give me a sec, I'm cooking dinner",
            "Assistant": "smells good from here.",
        },
    },
    {
        "id": "off_work",
        "expected": True,
        "category": "activity",
        "dialogue": {
            "User": "just got off work, heading home",
            "Assistant": "long day?",
        },
    },
    {
        "id": "meeting_starts",
        "expected": True,
        "category": "activity",
        "dialogue": {"User": "my meeting just started, brb", "Assistant": "go, I'll wait."},
    },
    {
        "id": "lights_off",
        "expected": True,
        "category": "activity",
        "dialogue": {"User": "okay, lights off now", "Assistant": "sleep well."},
    },
    # -- scene should stay the same ---------------------------------------
    {
        "id": "greeting",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "hey", "Assistant": "Hey, how's it going?"},
    },
    {
        "id": "filler",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "haha yeah", "Assistant": "right?"},
    },
    {
        "id": "mood_now",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {"User": "im sleepy", "Assistant": "go sleep then."},
    },
    {
        "id": "weather",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "what's the weather?", "Assistant": "I don't know."},
    },
    {
        "id": "compliment",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "your voice is nice", "Assistant": "thank you."},
    },
    {
        "id": "tease",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "you're such a nerd lol", "Assistant": "proudly."},
    },
    {
        "id": "ack",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "ok cool", "Assistant": "yeah."},
    },
    {
        "id": "question_ani",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "do you like movies?", "Assistant": "some of them, sure."},
    },
    {
        "id": "rhetorical",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {
            "User": "why is everything so annoying today?",
            "Assistant": "rough day?",
        },
    },
    {
        "id": "brb",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {"User": "brb", "Assistant": "I'll be here."},
    },
    {
        "id": "back",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {"User": "im back", "Assistant": "welcome back."},
    },
    {
        "id": "laugh",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "lmao", "Assistant": "glad you liked it."},
    },
    {
        "id": "clock",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "what time is it?", "Assistant": "late. very late."},
    },
    {
        "id": "goodnight",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "goodnight Ani", "Assistant": "goodnight, sleep well."},
    },
    {
        "id": "agree",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "sounds good", "Assistant": "great."},
    },
    {
        "id": "same_activity",
        "expected": False,
        "category": "continuation",
        "dialogue": {
            "User": "this boss is really hard",
            "Assistant": "try dodging left.",
        },
    },
    # -- multi-round: the latest line only resolves with earlier turns --------
    # Run with ``--context rich`` to feed ``history`` + previous state; with
    # ``--context minimal`` only the latest exchange is visible.
    {
        "id": "ctx_pronoun_leave",
        "expected": True,
        "category": "participant",
        "history": [
            {"role": "user", "content": "my friend Ken just showed up"},
            {"role": "assistant", "content": "hi Ken!"},
            {"role": "user", "content": "he's grabbing a beer"},
            {"role": "assistant", "content": "cool."},
        ],
        "dialogue": {"User": "he just left", "Assistant": "just us now."},
    },
    {
        "id": "ctx_chess_turn",
        "expected": False,
        "category": "continuation",
        "history": [
            {"role": "user", "content": "want to play a round of chess?"},
            {"role": "assistant", "content": "you're on."},
            {"role": "user", "content": "I moved my knight"},
            {"role": "assistant", "content": "bold."},
        ],
        "dialogue": {"User": "your turn", "Assistant": "thinking..."},
    },
    {
        "id": "ctx_cafe_smalltalk",
        "expected": False,
        "category": "continuation",
        "history": [
            {"role": "user", "content": "we're at the cafe now"},
            {"role": "assistant", "content": "cozy?"},
        ],
        "dialogue": {"User": "this coffee is good", "Assistant": "told you."},
    },
    {
        "id": "ctx_study_continue",
        "expected": False,
        "category": "continuation",
        "history": [
            {"role": "user", "content": "switching to studying for my exam now"},
            {"role": "assistant", "content": "good luck."},
        ],
        "dialogue": {"User": "this chapter is boring", "Assistant": "push through."},
    },
    {
        "id": "ctx_cook_starts",
        "expected": True,
        "category": "activity",
        "history": [
            {"role": "user", "content": "I'm home now"},
            {"role": "assistant", "content": "welcome back."},
        ],
        "dialogue": {"User": "okay, let's cook dinner", "Assistant": "let's."},
    },
    {
        "id": "ctx_sister_arrives",
        "expected": True,
        "category": "participant",
        "history": [
            {"role": "user", "content": "my sister is visiting today"},
            {"role": "assistant", "content": "fun!"},
        ],
        "dialogue": {"User": "she's here now", "Assistant": "hi sis!"},
    },
]


def _turns(dialogue: dict[str, str]) -> list[dict]:
    """Convert a ``speaker -> text`` exchange into role/content turns."""
    return [
        {
            "role": "user" if speaker.lower() == "user" else "assistant",
            "content": text,
        }
        for speaker, text in dialogue.items()
    ]


def _build_context(sample: dict, mode: str) -> Context:
    """Build ``minimal`` (latest exchange only) or ``rich`` (history + previous)."""
    if mode == "minimal":
        return Context(scene=SCENE, dialogue=sample["dialogue"])
    history = list(sample.get("history", ())) + _turns(sample["dialogue"])
    return Context(
        scene=SCENE,
        history=history,
        previous={
            "scene": SCENE,
            "relationship": "Ani and the user are still getting to know each other.",
        },
    )


def _score(context: Context, model: str, *, runs: int) -> float:
    scores: list[float] = []
    for _ in range(runs):
        response = systemone(
            model=model,
            state=context.state(),
            questions={
                "session": build_score_question(
                    SessionState.name, SessionState.criteria
                )
            },
        )
        answer = response.answers["session"]
        if not isinstance(answer, SystemOneScoreAnswer):
            raise TypeError("expected a score answer for session")
        scores.append(answer.score)
    return statistics.mean(scores)


def _metrics(rows: list[dict], threshold: float) -> dict[str, float]:
    tp = sum(1 for r in rows if r["expected"] and r["score"] >= threshold)
    fp = sum(1 for r in rows if not r["expected"] and r["score"] >= threshold)
    fn = sum(1 for r in rows if r["expected"] and r["score"] < threshold)
    tn = sum(1 for r in rows if not r["expected"] and r["score"] < threshold)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / len(rows) if rows else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }


def _report(rows: list[dict], threshold: float, show_samples: bool) -> None:
    print(f"\n=== session gate @ threshold {threshold:.2f} ===")
    m = _metrics(rows, threshold)
    print(
        f"TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']} | "
        f"precision={m['precision']:.2f} recall={m['recall']:.2f} "
        f"f1={m['f1']:.2f} accuracy={m['accuracy']:.2f}"
    )

    if not show_samples:
        return
    print(f"\n{'id':<16}{'score':>7}  {'expected':<9}{'pass':<6}category")
    for row in sorted(rows, key=lambda r: r["score"]):
        passed = row["score"] >= threshold
        flag = "" if passed == row["expected"] else "  <-- MISS"
        print(
            f"{row['id']:<16}{row['score']:>7.3f}  "
            f"{str(row['expected']):<9}{str(passed):<6}{row['category']}{flag}"
        )


def _sweep(rows: list[dict]) -> None:
    print("\n=== threshold sweep (best F1 first) ===")
    candidates = [round(0.5 + 0.05 * i, 2) for i in range(61)]
    scored = [(threshold, _metrics(rows, threshold)) for threshold in candidates]
    scored.sort(key=lambda item: (item[1]["f1"], item[1]["accuracy"]), reverse=True)
    print(f"{'thresh':>7} {'prec':>6} {'recall':>7} {'f1':>6} {'acc':>6}  tp/fp/fn/tn")
    for threshold, m in scored[:10]:
        print(
            f"{threshold:>7.2f} {m['precision']:>6.2f} {m['recall']:>7.2f} "
            f"{m['f1']:>6.2f} {m['accuracy']:>6.2f}  "
            f"{m['tp']}/{m['fp']}/{m['fn']}/{m['tn']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=SYSTEM_ONE_MODEL)
    parser.add_argument(
        "--runs", type=int, default=1, help="systemone calls per sample"
    )
    parser.add_argument("--threshold", type=float, default=SESSION_SCORE_THRESHOLD)
    parser.add_argument("--sweep", action="store_true", help="sweep thresholds")
    parser.add_argument("--show-samples", action="store_true")
    parser.add_argument(
        "--context",
        choices=["minimal", "rich"],
        default="minimal",
        help="minimal: latest exchange only; rich: multi-round history + previous state",
    )
    args = parser.parse_args()

    print(f"context={args.context}  runs={args.runs}")
    rows: list[dict] = []
    for sample in SAMPLES:
        score = _score(_build_context(sample, args.context), args.model, runs=args.runs)
        rows.append({**sample, "score": score})

    _report(rows, args.threshold, args.show_samples)
    if args.sweep:
        _sweep(rows)

    print("\nBy category:")
    categories: dict[str, list[dict]] = {}
    for row in rows:
        categories.setdefault(row["category"], []).append(row)
    for category, items in sorted(categories.items()):
        mean = statistics.mean(item["score"] for item in items)
        print(f"  {category:<14} n={len(items):<3} mean_score={mean:.3f}")


if __name__ == "__main__":
    main()
