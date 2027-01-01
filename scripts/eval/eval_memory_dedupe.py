"""Measure whether recall stops the append-only duplicate writes.

``Memory`` is append-only by design, so without reading what is already stored
the extractor happily re-writes a fact the user repeats. ``MemoryState`` now
recalls the relevant entries first and lets the model answer ``known`` (skip) or
``contradict`` (store the correction). This script compares the two arms on the
same inputs:

- ``no-recall``  - the old path: write whatever the model proposes.
- ``recall``     - recall the stored memories and pass them into the prompt.

For every case it seeds a throwaway ``Memory`` with ``existing``, runs the real
``MemoryState``, and reports whether a write happened. ``expect_write`` is the
ground truth: repeats should not write, new/contradicting facts should.

Run from the repo root::

    python scripts/eval/eval_memory_dedupe.py
    python scripts/eval/eval_memory_dedupe.py --show-prompts

Strictly diagnostic: every store is a temp directory, never ``data/``.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from nacremancer.memory import Memory  # noqa: E402
from nacremancer.system_one.notice import Context, MemoryState  # noqa: E402
from nacremancer.config import LLM  # noqa: E402

SCENE = "The companion, talking with the user late at night."
WITH_WHOM = "subj_user"

CASES = [
    {
        "id": "repeat_name",
        "existing": ["User's name is Yuki."],
        "dialogue": {"User": "my name is Yuki", "Assistant": "I know, Yuki."},
        "expect_write": False,
    },
    {
        "id": "repeat_home",
        "existing": ["User lives in Berlin."],
        "dialogue": {"User": "I live in Berlin, actually", "Assistant": "cool city."},
        "expect_write": False,
    },
    {
        "id": "repeat_pet",
        "existing": ["User has a cat named Mochi."],
        "dialogue": {"User": "my cat is named Mochi", "Assistant": "cute."},
        "expect_write": False,
    },
    {
        "id": "new_pet",
        "existing": ["User has a cat named Mochi."],
        "dialogue": {"User": "I adopted a dog named Rex", "Assistant": "congrats."},
        "expect_write": True,
    },
    {
        "id": "contradict_city",
        "existing": ["User lives in Berlin."],
        "dialogue": {"User": "actually I moved to Munich last month", "Assistant": "oh!"},
        "expect_write": True,
    },
]


def _turns(dialogue: dict[str, str]) -> list[dict]:
    return [
        {
            "role": "user" if speaker.lower() == "user" else "assistant",
            "content": text,
        }
        for speaker, text in dialogue.items()
    ]


def _run(case: dict, *, use_recall: bool, model: str) -> list[dict]:
    """Run one case against a fresh temp store; return the new entries."""
    with tempfile.TemporaryDirectory() as tmp:
        memory = Memory(Path(tmp) / "memory.sqlite3")
        try:
            for content in case["existing"]:
                memory.remember(content, with_whom=WITH_WHOM)
            before = {e.id for e in memory.recall("", with_whom=WITH_WHOM, limit=50)}

            context = Context(
                scene=SCENE,
                history=_turns(case["dialogue"]),
                with_whom=WITH_WHOM,
            )
            MemoryState(memory, model=model, use_recall=use_recall).update(context)

            after = memory.recall("", with_whom=WITH_WHOM, limit=50)
            return [e for e in after if e.id not in before]
        finally:
            memory.close()


def _verdict(written: int, expect_write: bool) -> str:
    decided_write = written > 0
    return "ok" if decided_write == expect_write else "MISS"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=LLM)
    args = parser.parse_args()

    print(f"model={args.model}\n")
    header = (
        f"{'case':<16}{'expect':<8}{'no-recall':<12}{'recall':<10}"
        f"{'verdict(recall)':<16}content"
    )
    print(header)
    print("-" * len(header))

    fixed = 0
    for case in CASES:
        base = _run(case, use_recall=False, model=args.model)
        deduped = _run(case, use_recall=True, model=args.model)
        verdict = _verdict(len(deduped), case["expect_write"])
        fixed += verdict == "ok"
        content = deduped[0].content if deduped else "-"
        print(
            f"{case['id']:<16}{str(case['expect_write']):<8}"
            f"{len(base):<12}{len(deduped):<10}{verdict:<16}{content}"
        )

    print(f"\nrecall arm correct on {fixed}/{len(CASES)} cases")


if __name__ == "__main__":
    main()
