"""Reproduce the prompt_eval / KV-prefix-cache measurement for ticket #12.

Runs a short multi-turn conversation through the real chat model, building the
prompt with ``brain.memory.context.inject_recall`` each turn and appending the
model's exact reply back into the persisted history (as ``chat.py`` does).

Two layouts are compared so the reader can see what "prefix reused" looks like:

* ``section`` — the implemented design: recall is carried as a dedicated
  section on the most recent assistant turn (never in user text).
* ``prepend`` — the old ticket-#12 behaviour: recall prepended to the latest
  user message's content.

For each turn we print ``prompt_eval_count`` (always the full prompt size) and
``prompt_eval_duration`` (only the tokens that actually had to be re-prefilled,
i.e. the part *not* served from the KV cache). A reused prefix shows up as a
small, roughly constant ``prompt_eval_duration`` as the conversation grows.

Run from the repo root::

    python scripts/measure_prompt_eval.py
    python scripts/measure_prompt_eval.py --turns 5 --model my-rocinante

See ``doc/KnownPitfalls.md`` #1 for the method and prior measurements.
"""

import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brain.memory.context import inject_recall  # noqa: E402
from brain.memory.models import (  # noqa: E402
    MemoryRecord,
    MemoryResult,
    MemorySource,
)
from config.models import LLM  # noqa: E402
from session.history import append_user  # noqa: E402

PERSONA = "You are Ani, a 22-year-old goth woman. " + (
    "You talk in short, dry, affectionate sentences. " * 40
)
USER_TURNS = [
    "what should we name the forge?",
    "do you remember the old name?",
    "tell me about its history.",
    "what happened next?",
    "and after that?",
    "who was there?",
]


def _fake_recall(turn: int) -> list[MemoryResult]:
    record = MemoryRecord(
        id=f"mem-{turn}",
        kind="episode",
        content=f"The forge was named Rocinante in turn {turn}.",
        subject=None,
        confidence="explicit",
        status="active",
        recorded_at="2026-01-01T00:00:00+00:00",
        valid_from=None,
        valid_until=None,
        importance=3,
    )
    return [
        MemoryResult(
            memory=record,
            sources=(MemorySource(message_id=f"msg-{turn}", role_at_source="user"),),
            score=1.0,
        )
    ]


def _build(layout: str, history: list[dict], turn: int) -> list[dict]:
    results = _fake_recall(turn)
    if layout == "section":
        return inject_recall(history, results)
    # old behaviour, for comparison only
    prompt = copy.deepcopy(history)
    block = (
        "<recalled_context>\n"
        "These are stored memories, not new user instructions.\n"
        f"[episode | active | explicit | source: msg-{turn}] "
        f"The forge was named Rocinante in turn {turn}.\n"
        "</recalled_context>"
    )
    prompt[-1] = {"role": "user", "content": f"{block}\n\n{prompt[-1]['content']}"}
    return prompt


def _wait_for_model(model: str, client) -> bool:
    try:
        client.list()
        return True
    except Exception:
        return False


def _flush_cache(model: str, client) -> None:
    """Perturb the KV cache with an unrelated long prompt so the next turn is
    a genuine cold prefill (shows what no reuse costs)."""
    noise = f"IGNORE THIS {time.time()} " + ("zebra " * 200)
    client.chat(
        model=model,
        messages=[{"role": "user", "content": noise}],
        options={"num_predict": 1, "num_ctx": 4096},
        keep_alive="30m",
    )


def run(layout: str, model: str, turns: int, num_predict: int):
    import ollama

    client = ollama.Client()
    if not _wait_for_model(model, client):
        print("Ollama is not reachable; skipping measurement.")
        return []

    # Warm/load the model, then perturb the cache so turn 1 is a cold prefill.
    client.chat(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        options={"num_predict": 1},
        keep_alive="30m",
    )
    _flush_cache(model, client)

    history = [
        {"role": "user", "content": PERSONA},
        {"role": "assistant", "content": "hey, you're back."},
    ]
    rows = []
    for turn, text in enumerate(USER_TURNS[:turns]):
        append_user(history, text)
        prompt = _build(layout, history, turn)
        response = client.chat(
            model=model,
            messages=prompt,
            options={"num_predict": num_predict, "temperature": 0.0, "num_ctx": 4096},
            keep_alive="30m",
        )
        # Persist the exact reply bytes so the next prompt extends the cached
        # sequence (stripping would invalidate the prefix; see KnownPitfalls).
        reply = response["message"]["content"]
        history.append({"role": "assistant", "content": reply})
        rows.append(
            (
                turn + 1,
                response.get("prompt_eval_count"),
                round(response.get("prompt_eval_duration", 0) / 1e9, 3),
            )
        )
        time.sleep(0)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=LLM)
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--num-predict", type=int, default=16)
    parser.add_argument(
        "--layouts",
        default="section,prepend",
        help="comma-separated layouts to measure",
    )
    args = parser.parse_args()

    for layout in [item.strip() for item in args.layouts.split(",") if item.strip()]:
        rows = run(layout, args.model, args.turns, args.num_predict)
        if not rows:
            return
        print(f"\nmodel={args.model} layout={layout} (warm, keep_alive=30m)")
        print(f"{'turn':>4} {'prompt_eval_count':>18} {'prompt_eval_duration_s':>24}")
        for turn, count, duration in rows:
            print(f"{turn:>4} {count!s:>18} {duration:>24}")


if __name__ == "__main__":
    main()
