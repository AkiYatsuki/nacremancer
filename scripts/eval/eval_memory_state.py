"""Benchmark the real ``MemoryState`` update path on multi-turn conversations.

Unlike ``scripts/eval/eval_memory_notice.py`` (which scores the retired kev 0-4
gate), this script drives the production path end to end: the same
``MemoryState.update(Context.from_turns(...))`` call, default model, prompt,
recall, parser, and a throwaway ``Memory`` store. Every scenario is a short
multi-turn conversation where each turn has an expected write / no-write
outcome, so the four capabilities are measured separately:

- capture: a new durable fact in the current turn is written.
- abstention: small talk / filler writes nothing.
- deduplication: a fact already stored, or present only in history, is not
  written again.
- correction: a contradicting observation writes the new fact while keeping
  the old entry (revision stays with dreaming).

Run from the repo root::

    python scripts/eval/eval_memory_state.py
    python scripts/eval/eval_memory_state.py --show-prompts
    python scripts/eval/eval_memory_state.py --scenario regression

Strictly diagnostic: every store is a temp directory, never ``data/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ollama import chat  # noqa: E402

from nacremancer.memory import Memory  # noqa: E402
from nacremancer.system_one.notice import (  # noqa: E402
    Context,
    MemoryState,
    parse_memory_proposal,
)
from nacremancer.config import LLM  # noqa: E402

SCENE = "The companion, talking with the user late at night."
WITH_WHOM = "subj_user"
# Companion builds history from the previous ``NOTICE_ROUNDS - 1`` rounds
# (NOTICE_ROUNDS = 3), i.e. the four messages before the current turn.
HISTORY_MESSAGES = 4

CAPABILITIES = ("capture", "abstention", "deduplication", "correction")

SCENARIOS: list[dict[str, Any]] = [
    {
        "id": "capture_facts",
        "turns": [
            {
                "user": "By the way, my name is Yuki.",
                "ani": "Nice to meet you properly, Yuki.",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["yuki"],
            },
            {
                "user": "I love jazz, especially Coltrane.",
                "ani": "Good taste. I'll keep that in mind.",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["jazz"],
            },
            {
                "user": "I have a job interview at Google next Friday.",
                "ani": "Good luck. Want to practice?",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["interview"],
            },
        ],
    },
    {
        "id": "abstain_smalltalk",
        "turns": [
            {
                "user": "im so tired lol",
                "ani": "long day?",
                "expect_write": False,
                "capability": "abstention",
            },
            {
                "user": "brb washing dishes",
                "ani": "ok.",
                "expect_write": False,
                "capability": "abstention",
            },
            {
                "user": "hahaha that's hilarious",
                "ani": "glad I could help.",
                "expect_write": False,
                "capability": "abstention",
            },
            {
                "user": "is it cold outside?",
                "ani": "I can't tell.",
                "expect_write": False,
                "capability": "abstention",
            },
        ],
    },
    {
        "id": "dedup_repeat_known",
        "seed": ["User's name is Yuki."],
        "turns": [
            {
                "user": "it's Yuki, by the way",
                "ani": "I know, Yuki.",
                "expect_write": False,
                "capability": "deduplication",
            },
            {
                "user": "still me, Yuki",
                "ani": "Good to hear from you.",
                "expect_write": False,
                "capability": "deduplication",
            },
        ],
    },
    {
        "id": "dedup_paraphrase",
        "seed": ["User lives in Berlin."],
        "turns": [
            {
                "user": "I'm based in Berlin nowadays.",
                "ani": "Berlin is a good city.",
                "expect_write": False,
                "capability": "deduplication",
            },
        ],
    },
    {
        "id": "correction_keeps_old",
        "seed": ["User lives in Berlin."],
        "expect_keep": ["User lives in Berlin."],
        "turns": [
            {
                "user": "Actually I moved to Munich last month.",
                "ani": "Oh, Munich! How do you like it?",
                "expect_write": True,
                "capability": "correction",
                "expect_content_contains": ["munich"],
            },
        ],
    },
    {
        "id": "history_disambiguation",
        "turns": [
            {
                "user": "My sister Mei is visiting next week.",
                "ani": "That sounds nice.",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["mei"],
            },
            {
                "user": "She's allergic to peanuts, by the way.",
                "ani": "Good to know. I'll remember that.",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["mei", "peanut"],
            },
            {
                "user": "anyway, how is your evening?",
                "ani": "Quiet, mostly.",
                "expect_write": False,
                "capability": "deduplication",
            },
        ],
    },
    {
        "id": "entity_explicit_reference",
        "turns": [
            {
                "user": "My sister Mei is visiting next week.",
                "ani": "That sounds nice.",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["mei"],
            },
            {
                "user": "She's allergic to peanuts, by the way.",
                "ani": "Good to know. I'll remember that.",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["mei", "peanut"],
            },
        ],
    },
    {
        "id": "entity_ambiguous_reference",
        "turns": [
            {
                "user": "My sister Mei and my friend Anna are visiting next week.",
                "ani": "That sounds fun.",
                "expect_write": True,
                "capability": "capture",
            },
            {
                "user": "She's allergic to peanuts, by the way.",
                "ani": "Good to know.",
                "expect_write": None,
                "capability": "capture",
                "expect_content_excludes": [
                    "mei",
                    "anna",
                    "user is allergic",
                    "sister is allergic",
                    "friend is allergic",
                ],
            },
        ],
    },
    {
        "id": "entity_first_person",
        "turns": [
            {
                "user": "I'm allergic to peanuts.",
                "ani": "Good to know. I'll remember that.",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["user", "peanut"],
            },
        ],
    },
    {
        "id": "regression_grok_overlap",
        "turns": [
            {
                "user": "I've been using Grok a lot for coding lately.",
                "ani": "Sounds handy.",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["grok"],
            },
            {
                "user": "my laptop fan is so loud today",
                "ani": "Maybe it needs a clean.",
                "expect_write": False,
                "capability": "deduplication",
                "expect_not_contains": ["grok"],
            },
            {
                "user": "anyway, it's really warm in here",
                "ani": "Open a window?",
                "expect_write": False,
                "capability": "deduplication",
                "expect_not_contains": ["grok"],
            },
        ],
    },
    {
        "id": "regression_408_overlap",
        "turns": [
            {
                "user": "I'm preparing for the 408 exam this December.",
                "ani": "That's a big exam. Good luck.",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["408"],
            },
            {
                "user": "do you want to hear a weird dream I had?",
                "ani": "Sure, tell me.",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["dream"],
                "expect_not_contains": ["408"],
            },
            {
                "user": "I think I'll make tea now",
                "ani": "Tea sounds nice.",
                "expect_write": False,
                "capability": "deduplication",
                "expect_not_contains": ["408"],
            },
        ],
    },
    {
        "id": "regression_beijing_overlap",
        "turns": [
            {
                "user": "I'm planning a trip to Beijing next month.",
                "ani": "Beijing should be interesting.",
                "expect_write": True,
                "capability": "capture",
                "expect_content_contains": ["beijing"],
            },
            {
                "user": "my neighbor's dog keeps barking",
                "ani": "That sounds annoying.",
                "expect_write": False,
                "capability": "deduplication",
                "expect_not_contains": ["beijing"],
            },
            {
                "user": "I should probably sleep soon",
                "ani": "Rest well.",
                "expect_write": False,
                "capability": "deduplication",
                "expect_not_contains": ["beijing"],
            },
        ],
    },
]


class _RecordingChat:
    """Wrap a chat callable and keep prompt/raw output for reporting."""

    def __init__(self, chat_fn: Callable[..., Any]) -> None:
        self._chat = chat_fn
        self.calls: list[dict[str, str]] = []

    def __call__(self, **kwargs: Any) -> Any:
        response = self._chat(**kwargs)
        messages = kwargs.get("messages") or []
        prompt = str(messages[-1].get("content", "")) if messages else ""
        try:
            raw = str(response.message.content)
        except Exception:
            raw = ""
        self.calls.append({"prompt": prompt, "raw": raw})
        return response


def _entries(memory: Memory) -> list[Any]:
    return memory.recall("", with_whom=WITH_WHOM, limit=500)


def _decision(raw: str) -> str | None:
    proposal = parse_memory_proposal(raw)
    if proposal is not None:
        return proposal.get("decision")
    # ``parse_memory_proposal`` maps abstain to None; surface it for reporting.
    try:
        data = json.loads(raw)
    except TypeError, ValueError:
        return None
    if isinstance(data, dict) and data.get("decision") == "abstain":
        return "abstain"
    return None


def _turn_context(
    history: list[dict[str, str]],
    new_turn: list[dict[str, str]],
    *,
    scenario_id: str,
    turn_id: int,
) -> Context:
    return Context.from_turns(
        history,
        new_turn=new_turn,
        scene=SCENE,
        with_whom=WITH_WHOM,
        session_id=scenario_id,
        turn_id=turn_id,
    )


def run_scenario(
    scenario: dict[str, Any],
    *,
    model: str = LLM,
    chat_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run one multi-turn scenario against a fresh temp ``Memory``."""
    recorder = _RecordingChat(chat_fn or chat)
    with tempfile.TemporaryDirectory() as tmp:
        memory = Memory(Path(tmp) / f"{scenario['id']}.sqlite3")
        try:
            for content in scenario.get("seed", ()):
                memory.remember(content, with_whom=WITH_WHOM)

            history: list[dict[str, str]] = []
            turns: list[dict[str, Any]] = []
            for index, turn in enumerate(scenario["turns"], start=1):
                new_turn = [{"role": "user", "content": turn["user"]}]
                ani = str(turn.get("ani", "")).strip()
                if ani:
                    new_turn.append({"role": "assistant", "content": ani})

                context = _turn_context(
                    history[-HISTORY_MESSAGES:],
                    new_turn,
                    scenario_id=scenario["id"],
                    turn_id=index,
                )
                before = {entry.id for entry in _entries(memory)}
                call_start = len(recorder.calls)
                MemoryState(memory, model=model, chat_fn=recorder).update(context)
                written = [
                    entry for entry in _entries(memory) if entry.id not in before
                ]

                raw = ""
                prompt = ""
                if len(recorder.calls) > call_start:
                    raw = recorder.calls[-1]["raw"]
                    prompt = recorder.calls[-1]["prompt"]

                wrote = bool(written)
                expected_write = turn.get("expect_write")
                write_ok = (
                    True if expected_write is None else wrote == bool(expected_write)
                )
                content_text = " ".join(entry.content for entry in written).lower()
                needed = [
                    str(text).lower()
                    for text in turn.get("expect_content_contains", ())
                ]
                content_ok = all(needle in content_text for needle in needed)
                forbidden = [
                    str(text).lower() for text in turn.get("expect_not_contains", ())
                ]
                reextracted = [
                    entry.content
                    for entry in written
                    if any(needle in entry.content.lower() for needle in forbidden)
                ]
                excluded = [
                    str(text).lower()
                    for text in turn.get("expect_content_excludes", ())
                ]
                excluded_found = [
                    entry.content
                    for entry in written
                    if any(needle in entry.content.lower() for needle in excluded)
                ]
                turns.append(
                    {
                        "index": index,
                        "capability": turn.get("capability", "capture"),
                        "expect_write": expected_write,
                        "wrote": wrote,
                        "decision": _decision(raw),
                        "content": [entry.content for entry in written],
                        "expected_content": [str(text) for text in needed],
                        "forbidden_content": [str(text) for text in forbidden],
                        "reextracted": reextracted,
                        "excluded_content": [str(text) for text in excluded],
                        "excluded_found": excluded_found,
                        "passed": (
                            write_ok
                            and content_ok
                            and not reextracted
                            and not excluded_found
                        ),
                        "prompt": prompt,
                    }
                )
                history.extend(new_turn)

            contents = {entry.content for entry in _entries(memory)}
            keep_checked = list(scenario.get("expect_keep", ()))
            keep_missing = [text for text in keep_checked if text not in contents]
            return {
                "id": scenario["id"],
                "turns": turns,
                "keep_checked": keep_checked,
                "keep_missing": keep_missing,
                "passed": all(turn["passed"] for turn in turns) and not keep_missing,
            }
        finally:
            memory.close()


def _print_scenario(result: dict[str, Any], *, show_prompts: bool) -> None:
    print(f"\n=== {result['id']} ===")
    for turn in result["turns"]:
        if turn.get("expect_write") is None:
            expected = "either"
        else:
            expected = "write" if turn["expect_write"] else "no-write"
        got = "write" if turn["wrote"] else "no-write"
        verdict = "ok" if turn["passed"] else "MISS"
        content = " | ".join(turn["content"]) or "-"
        print(
            f"  turn {turn['index']} [{turn['capability']}] "
            f"expect={expected} got={got} decision={turn['decision']} "
            f"{verdict} | {content}"
        )
        if not turn["passed"] and turn["expected_content"]:
            print(f"    expected content to contain: {turn['expected_content']}")
        if turn["reextracted"]:
            print(f"    MISS re-extracted old content: {turn['reextracted']}")
        if turn["excluded_found"]:
            print(f"    MISS guessed/forbidden subject: {turn['excluded_found']}")
        if show_prompts and turn["prompt"]:
            print("  --- prompt ---")
            print(turn["prompt"])
            print("  --- end prompt ---")
    if result["keep_missing"]:
        print(f"  MISS old entries no longer present: {result['keep_missing']}")


def _summary(results: list[dict[str, Any]]) -> None:
    print("\n=== summary ===")
    by_capability: dict[str, list[bool]] = {}
    for result in results:
        for turn in result["turns"]:
            by_capability.setdefault(turn["capability"], []).append(turn["passed"])
    for capability in CAPABILITIES:
        values = by_capability.pop(capability, [])
        if values:
            print(f"  {capability:<14}{sum(values)}/{len(values)}")
    for capability, values in sorted(by_capability.items()):
        print(f"  {capability:<14}{sum(values)}/{len(values)}")

    passed_turns = sum(turn["passed"] for result in results for turn in result["turns"])
    total_turns = sum(len(result["turns"]) for result in results)
    print(f"  {'turns':<14}{passed_turns}/{total_turns}")

    keep_checked = sum(1 for result in results if result["keep_checked"])
    if keep_checked:
        keep_ok = sum(
            1
            for result in results
            if result["keep_checked"] and not result["keep_missing"]
        )
        print(f"  {'keep_old':<14}{keep_ok}/{keep_checked}")

    overlap_turns = [
        turn
        for result in results
        for turn in result["turns"]
        if turn["forbidden_content"]
    ]
    if overlap_turns:
        clean = sum(1 for turn in overlap_turns if not turn["reextracted"])
        print(f"  {'overlap_clean':<14}{clean}/{len(overlap_turns)}")

    passed_scenarios = sum(result["passed"] for result in results)
    print(f"  {'scenarios':<14}{passed_scenarios}/{len(results)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=LLM)
    parser.add_argument(
        "--scenario",
        action="append",
        default=None,
        help="only run scenarios whose id contains this text (repeatable)",
    )
    parser.add_argument(
        "--show-prompts",
        action="store_true",
        help="print the exact prompt sent for each turn",
    )
    args = parser.parse_args()

    scenarios = SCENARIOS
    if args.scenario:
        patterns = list(args.scenario)
        scenarios = [
            scenario
            for scenario in SCENARIOS
            if any(pattern in scenario["id"] for pattern in patterns)
        ]
    if not scenarios:
        raise SystemExit("no matching scenarios")

    turns = sum(len(scenario["turns"]) for scenario in scenarios)
    print(f"model={args.model} scenarios={len(scenarios)} turns={turns}")
    results = [run_scenario(scenario, model=args.model) for scenario in scenarios]
    for result in results:
        _print_scenario(result, show_prompts=args.show_prompts)
    _summary(results)


if __name__ == "__main__":
    main()
