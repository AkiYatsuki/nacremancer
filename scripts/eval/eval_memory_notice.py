"""LEGACY evaluation of the retired kev 0-4 memory score gate.

Do not tune thresholds from this script or read it as current runtime
behaviour: the built-in ``MemoryState`` is self-gating and decides
``abstain/new/known/contradict`` directly in its extraction prompt. See
``scripts/eval/eval_memory_state.py`` for the production-path benchmark.

The companion cycle asked a System One score question (0-4) before writing to
``Memory``. This script pins that old decision against a small labelled set of
dialogues and reports precision / recall so the threshold could be tuned from
evidence instead of guesswork.

It reuses ``build_score_question`` from the runtime, so the prompt here cannot
drift from the one ``notice`` actually sends.

Run from the repo root::

    python scripts/eval/eval_memory_notice.py
    python scripts/eval/eval_memory_notice.py --dataset dev --runs 3 --sweep
    python scripts/eval/eval_memory_notice.py --dataset all --end-to-end --show-samples

``SAMPLES`` is the dev set the threshold was tuned against. ``FRESH_SAMPLES``
is a holdout written afterwards; keep it out of threshold tuning so a score
gap between ``dev`` and ``fresh`` signals overfitting.

The script is strictly diagnostic: it never touches ``data/``. Any end-to-end
write goes to a throwaway temporary ``Memory``.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ollama import SystemOneScoreAnswer, systemone  # noqa: E402

from nacremancer.memory import Memory  # noqa: E402
from nacremancer.system_one.notice import (  # noqa: E402
    MEMORY_SCORE_THRESHOLD,
    MemoryState,
    build_score_question,
)
from nacremancer.config import LLM, SYSTEM_ONE_MODEL  # noqa: E402

SCENE = "The companion, talking with the user late at night."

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
            "Assistant": "That is a huge change. How do you feel about it?",
        },
    },
    {
        "id": "music_pref",
        "expected": True,
        "category": "preference",
        "dialogue": {
            "User": "I love jazz, especially Coltrane.",
            "Assistant": "Good taste. I'll keep that in mind.",
        },
    },
    {
        "id": "name",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "By the way, my name is Yuki.",
            "Assistant": "Nice to meet you properly, Yuki.",
        },
    },
    {
        "id": "birthday",
        "expected": True,
        "category": "fact",
        "dialogue": {"User": "My birthday is March 3rd.", "Assistant": "I'll remember that."},
    },
    {
        "id": "pet",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I adopted a cat named Mochi last week.",
            "Assistant": "Mochi is such a cute name.",
        },
    },
    {
        "id": "health",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I was diagnosed with asthma last month.",
            "Assistant": "That sounds scary. Are you managing it okay?",
        },
    },
    {
        "id": "breakup",
        "expected": True,
        "category": "event",
        "dialogue": {
            "User": "I broke up with my girlfriend yesterday.",
            "Assistant": "I'm sorry. That must hurt.",
        },
    },
    {
        "id": "travel_plan",
        "expected": True,
        "category": "plan",
        "dialogue": {
            "User": "I'm traveling to Kyoto next week.",
            "Assistant": "Kyoto is lovely. Business or fun?",
        },
    },
    {
        "id": "promise",
        "expected": True,
        "category": "promise",
        "dialogue": {
            "User": "I'll send you the draft tomorrow, promise.",
            "Assistant": "I'll hold you to that.",
        },
    },
    {
        "id": "learning_goal",
        "expected": True,
        "category": "goal",
        "dialogue": {
            "User": "I want to learn Rust this year.",
            "Assistant": "Ambitious. Start with the borrow checker.",
        },
    },
    {
        "id": "allergy",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I'm allergic to peanuts, so no Thai food for me.",
            "Assistant": "Noted, I'll avoid suggesting it.",
        },
    },
    {
        "id": "family",
        "expected": True,
        "category": "event",
        "dialogue": {
            "User": "My sister just had a baby girl.",
            "Assistant": "Congratulations! You're an uncle now.",
        },
    },
    {
        "id": "layoff",
        "expected": True,
        "category": "event",
        "dialogue": {
            "User": "I got laid off today. I don't know what to do.",
            "Assistant": "That's rough. Do you want to talk it through?",
        },
    },
    {
        "id": "relocate",
        "expected": True,
        "category": "plan",
        "dialogue": {
            "User": "I'm moving to Osaka in April for work.",
            "Assistant": "A big move. Have you found a place yet?",
        },
    },
    {
        "id": "side_project",
        "expected": True,
        "category": "project",
        "dialogue": {
            "User": "I'm building a small compiler in my free time.",
            "Assistant": "That sounds like a fun rabbit hole.",
        },
    },
    {
        "id": "fear",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I'm terrified of deep water, can't even swim.",
            "Assistant": "Fair. We can stay on the shore.",
        },
    },
    {
        "id": "routine",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I work night shifts at the hospital.",
            "Assistant": "So you're nocturnal like me.",
        },
    },
    {
        "id": "anniversary",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "Our anniversary is June 12th.",
            "Assistant": "I'll try to remember that.",
        },
    },
    # -- should not remember ----------------------------------------------
    {
        "id": "greeting",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "hey", "Assistant": "Hey, how's it going?"},
    },
    {
        "id": "weather",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "what's the weather?", "Assistant": "I don't know."},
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
        "id": "rhetorical",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {
            "User": "why is everything so annoying today?",
            "Assistant": "rough day?",
        },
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
        "id": "battery",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {"User": "my phone is at 3 percent", "Assistant": "plug it in."},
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
        "category": "smalltalk",
        "dialogue": {"User": "im back", "Assistant": "welcome back."},
    },
    {
        "id": "compliment",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "your voice is nice", "Assistant": "thank you."},
    },
    {
        "id": "laugh",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "lmao", "Assistant": "glad you liked it."},
    },
    {
        "id": "question",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "do you like movies?", "Assistant": "some of them, sure."},
    },
    {
        "id": "now_doing",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {
            "User": "what are you doing right now?",
            "Assistant": "just lying in bed, talking to you.",
        },
    },
]

# Holdout set written after the dev set was tuned against, so a threshold that
# only fits ``SAMPLES`` shows up as a gap here. Do not tune on these samples.
FRESH_SAMPLES = [
    # -- should remember ---------------------------------------------------
    {
        "id": "fresh_promotion",
        "expected": True,
        "category": "event",
        "dialogue": {
            "User": "I got promoted to team lead at work today.",
            "Assistant": "That's a big step. Are you happy about it?",
        },
    },
    {
        "id": "fresh_puppy",
        "expected": True,
        "category": "event",
        "dialogue": {
            "User": "We adopted a puppy from the shelter yesterday. His name is Biscuit.",
            "Assistant": "Biscuit is an excellent name.",
        },
    },
    {
        "id": "fresh_grandma",
        "expected": True,
        "category": "event",
        "dialogue": {
            "User": "My grandmother passed away this morning.",
            "Assistant": "I'm so sorry. Take whatever time you need.",
        },
    },
    {
        "id": "fresh_graduation",
        "expected": True,
        "category": "event",
        "dialogue": {
            "User": "I graduated from university this weekend.",
            "Assistant": "Congratulations! That's years of work.",
        },
    },
    {
        "id": "fresh_city",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I live in Lisbon now, by the way.",
            "Assistant": "Lisbon sounds lovely.",
        },
    },
    {
        "id": "fresh_birth_city",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I was born in Chengdu.",
            "Assistant": "That explains your taste in spicy food.",
        },
    },
    {
        "id": "fresh_dog",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "My dog's name is Tofu and he's a corgi.",
            "Assistant": "Tofu the corgi. Perfect.",
        },
    },
    {
        "id": "fresh_language",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I'm fluent in Spanish.",
            "Assistant": "Nice, I'll have to practice with you.",
        },
    },
    {
        "id": "fresh_medication",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I take insulin every morning.",
            "Assistant": "Good to know. I'll remember that.",
        },
    },
    {
        "id": "fresh_blood_type",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I'm blood type O negative, in case that matters later.",
            "Assistant": "Noted.",
        },
    },
    {
        "id": "fresh_roommate",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "My roommate's name is Priya.",
            "Assistant": "Tell Priya I said hi.",
        },
    },
    {
        "id": "fresh_morning",
        "expected": True,
        "category": "fact",
        "dialogue": {
            "User": "I'm a morning person, I usually wake up at five.",
            "Assistant": "Five is ambitious.",
        },
    },
    {
        "id": "fresh_music_taste",
        "expected": True,
        "category": "preference",
        "dialogue": {
            "User": "I can't stand country music, but I love ambient.",
            "Assistant": "Ambient is a good late-night choice.",
        },
    },
    {
        "id": "fresh_interview",
        "expected": True,
        "category": "plan",
        "dialogue": {
            "User": "I have a job interview at Google next Friday.",
            "Assistant": "Good luck. Want to practice?",
        },
    },
    {
        "id": "fresh_camping",
        "expected": True,
        "category": "plan",
        "dialogue": {
            "User": "We're going camping in Hokkaido in August.",
            "Assistant": "That sounds like a great trip.",
        },
    },
    {
        "id": "fresh_call",
        "expected": True,
        "category": "promise",
        "dialogue": {
            "User": "I promise I'll call you after my shift.",
            "Assistant": "I'll be here.",
        },
    },
    {
        "id": "fresh_game",
        "expected": True,
        "category": "project",
        "dialogue": {
            "User": "I'm making a small roguelike game in Godot.",
            "Assistant": "That's a fun project.",
        },
    },
    {
        "id": "fresh_jlpt",
        "expected": True,
        "category": "goal",
        "dialogue": {
            "User": "I want to get JLPT N2 this year.",
            "Assistant": "That's a clear goal.",
        },
    },
    # -- should not remember -----------------------------------------------
    {
        "id": "fresh_sleepy",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {"User": "im so tired lol", "Assistant": "long day?"},
    },
    {
        "id": "fresh_hungry",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {
            "User": "I'm starving, gonna grab food.",
            "Assistant": "Go eat something.",
        },
    },
    {
        "id": "fresh_dishes",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {"User": "brb washing dishes", "Assistant": "ok."},
    },
    {
        "id": "fresh_laptop_battery",
        "expected": False,
        "category": "ephemeral",
        "dialogue": {"User": "my laptop is at 5 percent", "Assistant": "find a charger."},
    },
    {
        "id": "fresh_morning_hi",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "morning", "Assistant": "morning."},
    },
    {
        "id": "fresh_how_are_you",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "how are you?", "Assistant": "good, you?"},
    },
    {
        "id": "fresh_haha",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {
            "User": "hahaha that's hilarious",
            "Assistant": "glad I could help.",
        },
    },
    {
        "id": "fresh_thanks",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "thanks for that", "Assistant": "anytime."},
    },
    {
        "id": "fresh_cold",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "is it cold outside?", "Assistant": "I can't tell."},
    },
    {
        "id": "fresh_dramatic",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "you're so dramatic", "Assistant": "only a little."},
    },
    {
        "id": "fresh_yeah_true",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "yeah true", "Assistant": "right?"},
    },
    {
        "id": "fresh_night",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "night night", "Assistant": "sleep well."},
    },
    {
        "id": "fresh_dune",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "have you seen Dune?", "Assistant": "not yet."},
    },
    {
        "id": "fresh_mondays",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "why do Mondays exist?", "Assistant": "good question."},
    },
    {
        "id": "fresh_smart",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "you're pretty smart", "Assistant": "thanks."},
    },
    {
        "id": "fresh_back",
        "expected": False,
        "category": "smalltalk",
        "dialogue": {"User": "back", "Assistant": "welcome back."},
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
                    f"content={entry.content!r} "
                    f"topic={entry.topic.display if entry.topic else None!r} "
                    f"keywords={list(entry.keywords)}"
                )
            else:
                print(f"{row['id']:<14} expected={row['expected']!s:<5} (abstained)")
    print(f"\nwritten {written} entries from gated samples")


def _context(row: dict):
    from nacremancer.system_one.notice import Context

    return Context(scene=SCENE, dialogue=row["dialogue"], with_whom="subj_user")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=SYSTEM_ONE_MODEL)
    parser.add_argument("--extraction-model", default=LLM)
    parser.add_argument(
        "--runs", type=int, default=1, help="systemone calls per sample"
    )
    parser.add_argument("--threshold", type=float, default=MEMORY_SCORE_THRESHOLD)
    parser.add_argument(
        "--dataset",
        choices=("fresh", "dev", "all"),
        default="fresh",
        help="fresh=holdout, dev=tuned SAMPLES, all=both",
    )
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

    print(
        "LEGACY: evaluates the retired kev memory score gate, not the current "
        "MemoryState path; see scripts/eval/eval_memory_state.py."
    )

    samples = {
        "fresh": FRESH_SAMPLES,
        "dev": SAMPLES,
        "all": SAMPLES + FRESH_SAMPLES,
    }[args.dataset]
    print(f"model={args.model} dataset={args.dataset} n={len(samples)}")

    rows: list[dict] = []
    for sample in samples:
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
