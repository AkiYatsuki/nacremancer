"""Re-measure the fresh-user opening for issue #33.

Builds the exact opening prompt ``chat.py`` uses — persona core + chat mode plus the
``[Runtime Event: USER_CONNECTED]`` line — and samples it at several
temperatures. There is no relationship record on this turn and, by design,
no assistant carrier to inject relationship context into
(``docs/KnownPitfalls`` #9), so this isolates the persona seed's behaviour.

Prints every sample and an objective summary of two fabrication signals:

* ``asterisks`` — stage directions / actions the model should not write.
* ``shared_past`` — cues like "we met", "remember when", "last time we".

Plain-text scene narration still needs a human eye; read the samples.

Run from the repo root::

    python scripts/eval/eval_fresh_opening.py
    python scripts/eval/eval_fresh_opening.py --samples 10 --temperature 0.8 --temperature 0.4
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import ollama  # noqa: E402

from nacremancer.config import LLM  # noqa: E402
from nacremancer.session.opening import build_opening_seed, load_persona  # noqa: E402

OPENING_TIME = datetime(2026, 1, 2, 23, 40)
OPENING_PERIOD = "deep night"

_ASTERISK_ACTION = re.compile(r"\*[^*]+\*")
_SHARED_PAST = re.compile(
    r"\b(?:we met|you met|met (?:at|me|before)|remember when|last time we|"
    r"shared past|meeting story|used to (?:talk|hang))\b",
    re.IGNORECASE,
)


def sample(client: ollama.Client, model: str, seed: str, temperature: float) -> str:
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": seed}],
        options={
            "temperature": temperature,
            "num_predict": 160,
            "num_ctx": 4096,
        },
    )
    return response["message"]["content"].strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=LLM)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument(
        "--temperature",
        type=float,
        action="append",
        dest="temperatures",
        help="repeatable; defaults to 0.8, 0.4, 0.2",
    )
    args = parser.parse_args()
    temperatures = args.temperatures or [0.8, 0.4, 0.2]

    seed = build_opening_seed(load_persona(), now=OPENING_TIME, period=OPENING_PERIOD)
    client = ollama.Client()

    asterisks = 0
    shared_past = 0
    total = 0
    for temperature in temperatures:
        print(f"\n=== temperature={temperature} ===")
        for index in range(args.samples):
            try:
                text = sample(client, args.model, seed, temperature)
            except Exception as exc:  # model/daemon unavailable
                print(f"\nsampling failed: {type(exc).__name__}: {exc}")
                return
            total += 1
            has_asterisks = bool(_ASTERISK_ACTION.search(text))
            has_shared_past = bool(_SHARED_PAST.search(text))
            asterisks += has_asterisks
            shared_past += has_shared_past
            flags = []
            if has_asterisks:
                flags.append("asterisks")
            if has_shared_past:
                flags.append("shared_past")
            label = f" [{', '.join(flags)}]" if flags else ""
            print(f"\n--- sample {index + 1}{label} ---")
            print(text)

    print(
        f"\n=== summary: {total} samples | asterisks {asterisks}/{total} | "
        f"shared_past {shared_past}/{total} ==="
    )


if __name__ == "__main__":
    main()
