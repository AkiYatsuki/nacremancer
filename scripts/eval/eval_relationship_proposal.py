"""Measure whether the runtime model can produce a valid Relationship proposal.

The Relationship domain never lets the model touch the database directly
(``RELATIONSHIP.md`` §12). Instead the model emits a structured proposal and the
runtime validates/applies it. Before wiring that into ``chat.py`` we must know
how reliably the local model can (a) emit parseable JSON and (b) pass
``apply_proposal`` validation.

This script isolates that capability: a separate, persona-free prompt asks the
model for one JSON proposal for a given conversation snippet. Each sample is
parsed and then run through the real validator against a throwaway store. It
reports four counts per temperature:

* ``json_ok``  — response contained a parseable JSON object.
* ``valid``    — proposal passed ``apply_proposal`` (state committed).
* ``evidence`` — proposal wrongly included ``evidence_ids`` (rejected here,
  because production ``Relationship()`` has no evidence resolver wired).
* ``changed``  — mean number of changed fields for valid proposals.

Run from the repo root::

    python scripts/eval/eval_relationship_proposal.py
    python scripts/eval/eval_relationship_proposal.py --samples 8 --temperature 0.2
    python scripts/eval/eval_relationship_proposal.py --permit-evidence

The script is strictly diagnostic: it never writes to the real
``data/relationship`` store.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import ollama  # noqa: E402

from nacremancer.relationship_extractor import (  # noqa: E402
    build_extraction_prompt,
    extract_json,
)
from nacremancer.config import LLM  # noqa: E402
from nacremancer.relationship import Relationship, Subject  # noqa: E402

# Realistic exchanges: each carries relational evidence that could move a
# dimension or an attitude estimate. Kept short so the model focuses on output
# shape rather than long context.
SNIPPETS = {
    "trust_share": (
        "User: honestly i've been really stressed about this exam, like i can't "
        "eat. i don't usually tell people that.\n"
        "Assistant: hey, that sounds heavy. i'm glad you told me. what's the worst part?"
    ),
    "warm_banter": (
        "User: your voice is honestly so calming, i could listen all night.\n"
        "Assistant: stop, you're gonna make me blush. but okay, keep talking."
    ),
    "dismissive": (
        "User: whatever, this is boring. don't bother.\nAssistant: oh. okay then."
    ),
    "familiar_routine": (
        "User: hey again, back for our usual late-night chat.\n"
        "Assistant: you're predictable in the best way. pull up."
    ),
    "boundary": (
        "User: i'd rather not talk about that. it's private.\n"
        "Assistant: that's fair, i won't push. we can talk about something else."
    ),
}


def _fresh_relationship(*, permit_evidence: bool = False) -> Relationship:
    rel = Relationship(
        Path(tempfile.mkdtemp()) / "persons",
        evidence_exists=(lambda _id: True) if permit_evidence else None,
    )
    rel.upsert_subject(Subject("subj_agent", "agent"))
    rel.upsert_subject(Subject("subj_user", "human"))
    rel.create_record("subj_agent", "subj_user")
    return rel


def _has_evidence(proposal: dict) -> bool:
    updates = proposal.get("dimension_updates") or {}
    for spec in updates.values():
        if isinstance(spec, dict) and spec.get("evidence_ids"):
            return True
        if isinstance(spec, dict):
            continue
    for item in proposal.get("relationship_assessments") or []:
        if isinstance(item, dict) and item.get("evidence_ids"):
            return True
    estimate = proposal.get("other_attitude_estimate")
    if isinstance(estimate, dict) and estimate.get("evidence_ids"):
        return True
    return bool(proposal.get("evidence_ids"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=LLM)
    parser.add_argument("--samples", type=int, default=5, help="samples per snippet")
    parser.add_argument(
        "--temperature",
        type=float,
        action="append",
        dest="temperatures",
        help="repeatable; defaults to 0.2 and 0.8",
    )
    parser.add_argument(
        "--permit-evidence",
        action="store_true",
        help="accept evidence_ids (simulate a wired resolver); default rejects them",
    )
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="print each raw model response (truncated)",
    )
    args = parser.parse_args()
    temperatures = args.temperatures or [0.2, 0.8]

    try:
        client = ollama.Client()
        client.chat(
            model=args.model,
            messages=[{"role": "user", "content": "ping"}],
            options={"num_predict": 1},
        )
    except Exception as exc:  # model/daemon unavailable
        print(f"model unavailable: {type(exc).__name__}: {exc}")
        return

    grand_total = 0
    grand_valid = 0

    for temperature in temperatures:
        json_ok = valid = evidence = 0
        changed_counts: list[int] = []
        total = 0
        print(f"\n=== temperature={temperature} ===")
        for name, snippet in SNIPPETS.items():
            for index in range(args.samples):
                try:
                    response = client.chat(
                        model=args.model,
                        messages=[
                            {
                                "role": "user",
                                "content": build_extraction_prompt(snippet),
                            }
                        ],
                        options={
                            "temperature": temperature,
                            "num_predict": 400,
                            "num_ctx": 4096,
                        },
                    )
                    raw = response["message"]["content"]
                except Exception as exc:
                    print(
                        f"\n[{name} {index + 1}] sampling failed: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    continue

                total += 1
                if args.show_raw:
                    print(f"\n[{name} {index + 1}] raw: {raw.strip()[:400]!r}")

                proposal = extract_json(raw)
                if proposal is None:
                    print(f"[{name} {index + 1}] json: FAIL")
                    continue
                json_ok += 1

                if _has_evidence(proposal):
                    evidence += 1
                    if not args.permit_evidence:
                        print(
                            f"[{name} {index + 1}] json: ok | invalid: included "
                            f"evidence_ids (resolver not wired)"
                        )
                        continue

                rel = _fresh_relationship(permit_evidence=args.permit_evidence)

                try:
                    result = rel.apply_proposal("subj_user", proposal)
                except Exception as exc:
                    print(f"[{name} {index + 1}] json: ok | rejected: {exc}")
                    continue

                valid += 1
                changed_counts.append(len(result.changed_fields))
                print(
                    f"[{name} {index + 1}] json: ok | valid | "
                    f"changed={result.changed_fields}"
                )

        mean_changed = statistics.mean(changed_counts) if changed_counts else 0.0
        print(
            f"\n--- summary temp={temperature}: samples={total} | "
            f"json_ok {json_ok}/{total} | valid {valid}/{total} | "
            f"evidence {evidence}/{total} | mean_changed={mean_changed:.2f} ---"
        )
        grand_total += total
        grand_valid += valid

    if grand_total:
        print(
            f"\n=== overall: valid {grand_valid}/{grand_total} "
            f"({grand_valid / grand_total:.0%}) ==="
        )


if __name__ == "__main__":
    main()
