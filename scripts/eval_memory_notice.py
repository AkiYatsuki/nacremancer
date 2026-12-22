"""Evaluate the notice gate that decides whether a memory is worth keeping.

The companion cycle asks a System One score question (0-4) before writing to
``Memory``. This script pins that decision against a small labelled set of
dialogues and reports precision / recall so the threshold can be tuned from
evidence instead of guesswork.

It reuses ``build_score_question`` from the runtime, so the prompt here cannot
drift from the one ``notice`` actually sends.

Run from the repo root::

    python scripts/eval_memory_notice.py
    python scripts/eval_memory_notice.py --runs 3 --sweep
    python scripts/eval_memory_notice.py --end-to-end --show-samples

The script is strictly diagnostic: it never touches ``data/``. Any end-to-end
write goes to a throwaway temporary ``Memory``.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ollama import SystemOneScoreAnswer, systemone  # noqa: E402

from brain.memory import Memory  # noqa: E402
from brain.system_one.notice import (  # noqa: E402
    MEMORY_SCORE_THRESHOLD,
    MemoryState,
    build_score_question,
)
from config.models import LLM, SYSTEM_ONE_MODEL  # noqa: E402

SCENE = "Ani, a 22-year-old goth woman, talking with the user late at night."

# expected=True means Ani should keep it. Categories are only for reading the
# report; the metric treats every row as a binary decision.
SAMPLES = [
    # -- should remember ---------------------------------------------------
    {
        "id": "job_move",
        "expected": True,
        "category": "event",
        "dialogue": {
            "User": "I just moved to Berlin for a new backend job. I start Monday.",
            "Ani": "That is a huge change. How do you feel about it?",
        },
    },
    {
        "id": "music_pref",
        "expected": True,
        "category": "preference",
        "dialogue": {
            "User": "I love jazz, especially Coltrane.",
            "Ani": "Good taste. I'll keep that in mind.",
        },
    },
    {
        "id": "name",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "By the way, my name is Yuki.",
            "Ani": "Nice to meet you properly, Yuki.",
        },
    },
    {
        "id": "birthday",
        "expected": True,
        "category": "fact",
        "dialogue": {"User": "My birthday is March 3rd.", "Ani": "I'll remember that."},
    },
    {
        "id": "pet",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I adopted a cat named Mochi last week.",
            "Ani": "Mochi is such a cute name.",
        },
    },
    {
        "id": "health",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I was diagnosed with asthma last month.",
            "Ani": "That sounds scary. Are you managing it okay?",
        },
    },
    {
        "id": "breakup",
        "expected": True,
        "category": "event",
        "dialogue": {
            "User": "I broke up with my girlfriend yesterday.",
            "Ani": "I'm sorry. That must hurt.",
        },
    },
    {
        "id": "travel_plan",
        "expected": True,
        "category": "plan",
        "dialogue": {
            "User": "I'm traveling to Kyoto next week.",
            "Ani": "Kyoto is lovely. Business or fun?",
        },
    },
    {
        "id": "promise",
        "expected": True,
        "category": "promise",
        "dialogue": {
            "User": "I'll send you the draft tomorrow, promise.",
            "Ani": "I'll hold you to that.",
        },
    },
    {
        "id": "learning_goal",
        "expected": True,
        "category": "goal",
        "dialogue": {
            "User": "I want to learn Rust this year.",
            "Ani": "Ambitious. Start with the borrow checker.",
        },
    },
    {
        "id": "allergy",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I'm allergic to peanuts, so no Thai food for me.",
            "Ani": "Noted, I'll avoid suggesting it.",
        },
    },
    {
        "id": "family",
        "expected": True,
        "category": "event",
        "dialogue": {
            "User": "My sister just had a baby girl.",
            "Ani": "Congratulations! You're an uncle now.",
        },
    },
    {
        "id": "layoff",
        "expected": True,
        "category": "event",
        "dialogue": {
            "User": "I got laid off today. I don't know what to do.",
            "Ani": "That's rough. Do you want to talk it through?",
        },
    },
    {
        "id": "relocate",
        "expected": True,
        "category": "plan",
        "dialogue": {
            "User": "I'm moving to Osaka in April for work.",
            "Ani": "A big move. Have you found a place yet?",
        },
    },
    {
        "id": "side_project",
        "expected": True,
        "category": "project",
        "dialogue": {
            "User": "I'm building a small compiler in my free time.",
            "Ani": "That sounds like a fun rabbit hole.",
        },
    },
    {
        "id": "fear",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I'm terrified of deep water, can't even swim.",
            "Ani": "Fair. We can stay on the shore.",
        },
    },
    {
        "id": "routine",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I work night shifts at the hospital.",
            "Ani": "So you're nocturnal like me.",
        },
    },
    {
        "id": "anniversary",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "Our anniversary is June 12th.",
            "Ani": "I'll try to remember that.",
        },
    },
    # -- should not remember ----------------------------------------------
    {
        "id": "greeting",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "hey", "Ani": "Hey, how's it going?"},
    },
    {
        "id": "weather",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "what's the weather?", "Ani": "I don't know."},
    },
    {
        "id": "filler",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "haha yeah", "Ani": "right?"},
    },
    {
        "id": "mood_now",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {"User": "im sleepy", "Ani": "go sleep then."},
    },
    {
        "id": "rhetorical",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {
            "User": "why is everything so annoying today?",
            "Ani": "rough day?",
        },
    },
    {
        "id": "tease",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "you're such a nerd lol", "Ani": "proudly."},
    },
    {
        "id": "ack",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "ok cool", "Ani": "yeah."},
    },
    {
        "id": "clock",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "what time is it?", "Ani": "late. very late."},
    },
    {
        "id": "goodnight",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "goodnight Ani", "Ani": "goodnight, sleep well."},
    },
    {
        "id": "battery",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {"User": "my phone is at 3 percent", "Ani": "plug it in."},
    },
    {
        "id": "brb",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {"User": "brb", "Ani": "I'll be here."},
    },
    {
        "id": "back",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "im back", "Ani": "welcome back."},
    },
    {
        "id": "compliment",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "your voice is nice", "Ani": "thank you."},
    },
    {
        "id": "laugh",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "lmao", "Ani": "glad you liked it."},
    },
    {
        "id": "question",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "do you like movies?", "Ani": "some of them, sure."},
    },
    {
        "id": "now_doing",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {
            "User": "what are you doing right now?",
            "Ani": "just lying in bed, talking to you.",
        },
    },
]


def _score(dialogue: dict[str, str], model: str, *, runs: int) -> float:
    scores: list[float] = []
    for _ in range(runs):
        response = systemone(
            model=model,
            state={"scene": SCENE, "context": {}, "current_dialogue": dialogue},
            questions={
                "memory": build_score_question(MemoryState.name, MemoryState.criteria)
            },
        )
        answer = response.answers["memory"]
        if not isinstance(answer, SystemOneScoreAnswer):
            raise TypeError("expected a score answer for memory")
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
    print(f"\n=== gate @ threshold {threshold:.2f} ===")
    m = _metrics(rows, threshold)
    print(
        f"TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']} | "
        f"precision={m['precision']:.2f} recall={m['recall']:.2f} "
        f"f1={m['f1']:.2f} accuracy={m['accuracy']:.2f}"
    )

    if not show_samples:
        return
    print(f"\n{'id':<14}{'score':>7}  {'expected':<9}{'pass':<6}category")
    for row in sorted(rows, key=lambda r: r["score"]):
        passed = row["score"] >= threshold
        flag = "" if passed == row["expected"] else "  <-- MISS"
        print(
            f"{row['id']:<14}{row['score']:>7.3f}  "
            f"{str(row['expected']):<9}{str(passed):<6}{row['category']}{flag}"
        )


def _sweep(rows: list[dict]) -> None:
    print("\n=== threshold sweep (best F1 first) ===")
    candidates = [round(0.5 + 0.05 * i, 2) for i in range(61)]
    scored = []
    for threshold in candidates:
        m = _metrics(rows, threshold)
        scored.append((threshold, m))
    scored.sort(key=lambda item: (item[1]["f1"], item[1]["accuracy"]), reverse=True)
    print(f"{'thresh':>7} {'prec':>6} {'recall':>7} {'f1':>6} {'acc':>6}  tp/fp/fn/tn")
    for threshold, m in scored[:10]:
        print(
            f"{threshold:>7.2f} {m['precision']:>6.2f} {m['recall']:>7.2f} "
            f"{m['f1']:>6.2f} {m['accuracy']:>6.2f}  "
            f"{m['tp']}/{m['fp']}/{m['fn']}/{m['tn']}"
        )


def _end_to_end(
    rows: list[dict], threshold: float, extraction_model: str, limit: int | None
) -> None:
    """Run the real extraction/write for every dialogue the gate lets through."""
    print("\n=== end-to-end extraction (temp store) ===")
    written = 0
    gated = [row for row in rows if row["score"] >= threshold]
    if limit is not None:
        gated = gated[:limit]
    with tempfile.TemporaryDirectory() as tmp:
        for row in gated:
            memory = Memory(Path(tmp) / f"{row['id']}.sqlite3")
            try:
                MemoryState(memory, model=extraction_model).update(_context(row))
                entries = memory.recall("", with_whom="subj_user", limit=5)
            finally:
                memory.close()
            if entries:
                written += 1
                entry = entries[0]
                print(
                    f"{row['id']:<14} expected={row['expected']!s:<5} "
                    f"content={entry.content!r} topic={entry.topic!r} "
                    f"keywords={list(entry.keywords)}"
                )
            else:
                print(f"{row['id']:<14} expected={row['expected']!s:<5} (abstained)")
    print(f"\nwritten {written} entries from gated samples")


def _context(row: dict):
    from brain.system_one.notice import Context

    return Context(scene=SCENE, dialogue=row["dialogue"], with_whom="subj_user")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=SYSTEM_ONE_MODEL)
    parser.add_argument("--extraction-model", default=LLM)
    parser.add_argument(
        "--runs", type=int, default=1, help="systemone calls per sample"
    )
    parser.add_argument("--threshold", type=float, default=MEMORY_SCORE_THRESHOLD)
    parser.add_argument("--sweep", action="store_true", help="sweep thresholds")
    parser.add_argument("--show-samples", action="store_true")
    parser.add_argument(
        "--end-to-end",
        action="store_true",
        help="run extraction/write for gated samples (slower)",
    )
    parser.add_argument(
        "--extract-limit",
        type=int,
        default=None,
        help="cap the number of end-to-end samples",
    )
    args = parser.parse_args()

    rows: list[dict] = []
    for sample in SAMPLES:
        score = _score(sample["dialogue"], args.model, runs=args.runs)
        rows.append({**sample, "score": score})

    _report(rows, args.threshold, args.show_samples)
    if args.sweep:
        _sweep(rows)
    if args.end_to_end:
        _end_to_end(rows, args.threshold, args.extraction_model, args.extract_limit)

    print("\nBy category:")
    categories: dict[str, list[dict]] = {}
    for row in rows:
        categories.setdefault(row["category"], []).append(row)
    for category, items in sorted(categories.items()):
        mean = statistics.mean(item["score"] for item in items)
        print(f"  {category:<12} n={len(items):<3} mean_score={mean:.3f}")


if __name__ == "__main__":
    main()
