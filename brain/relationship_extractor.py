"""Turn a conversation snippet into a validated Relationship proposal.

The Relationship domain is model-independent (``RELATIONSHIP.md`` §12): the
model never writes the database, it only emits a structured proposal that the
runtime validates and applies. This module is the model-facing half of that
contract, kept outside ``relationship/`` so the domain stays free of network
and model dependencies.

The call is deliberately **separate from the spoken dialogue**: it uses its own
persona-free extraction prompt and never feeds back into what the persona says. Output
is parsed as JSON and pushed through ``Relationship.apply_proposal``; any
failure is swallowed (best-effort) so a bad extraction never breaks chat.

Scope note: only the four subjective dimensions are extracted here. An
attitude estimate requires verifiable ``evidence_ids`` (``assess_attitude``
forcibly returns ``unknown`` without them), so that slice needs Memory evidence
wiring before it can persist; it is intentionally left out for now.

Diagnostic logging is opt-in via ``NACRE_RELATIONSHIP_LOG=1`` (same switch style
as ``NACRE_TIMING``).
"""

from __future__ import annotations

import json
import logging
import os

import ollama

from config.models import LLM
from persona import current_name
from relationship import Relationship
from relationship.state import DIMENSION_RANGES

logger = logging.getLogger(__name__)

# 默认静默；设置 NACRE_RELATIONSHIP_LOG=1 打开抽取/校验的调试输出。
LOG_ENABLED = os.environ.get("NACRE_RELATIONSHIP_LOG", "").strip().lower() in (
    "1",
    "true",
    "yes",
    "on",
)

DEFAULT_TEMPERATURE = 0.2


def _log(message: str) -> None:
    if LOG_ENABLED:
        print(f"[relationship] {message}", flush=True)


def conversation_snippet(
    messages: list[dict], *, rounds: int = 2, agent_name: str | None = None
) -> str:
    """Render the last ``rounds`` user/assistant exchanges as plain text.

    Only real user turns and the persona's replies are included; injected
    context is never part of ``session.messages``, so nothing fabricated leaks
    in.
    """
    agent = agent_name or current_name()
    tail = [m for m in messages if m.get("role") in ("user", "assistant")]
    # Keep an even tail so the boundary stays on a user turn where possible.
    tail = tail[-(rounds * 2 + 1) :]
    lines: list[str] = []
    for message in tail:
        speaker = "User" if message["role"] == "user" else agent
        content = str(message.get("content", "")).strip()
        if content:
            lines.append(f"{speaker}: {content}")
    return "\n".join(lines)


def build_extraction_prompt(snippet: str, *, agent_name: str | None = None) -> str:
    """Build the persona-free prompt that asks only for one JSON proposal."""
    agent = agent_name or current_name()
    ranges = ", ".join(
        f"{name} [{low}..{high}]" for name, (low, high) in DIMENSION_RANGES.items()
    )
    return (
        "You are a relationship-state extractor. Read the conversation snippet "
        f"and output ONE JSON object that updates {agent}'s subjective relationship "
        "state toward the user. Do not roleplay, explain, or add prose.\n\n"
        "Rules:\n"
        "- Output ONLY the JSON object. No markdown fences, no commentary.\n"
        "- Allowed subjective dimension names and ranges: " + ranges + ".\n"
        "- Only include a dimension when the snippet gives evidence for it.\n"
        "- Do NOT include evidence_ids; leave them out entirely.\n"
        "- Do NOT output other_attitude_estimate or relationship_assessments.\n"
        "- Allowed keys: dimension_updates, reason.\n\n"
        "Current state: all dimensions unknown; no assessments; attitude unknown.\n\n"
        "Schema example:\n"
        '{"dimension_updates": {"trust": {"value": 0.2, "confidence": 0.6}}, '
        '"reason": "user shared a private worry"}\n\n'
        "Conversation snippet:\n" + snippet + "\n\nJSON:"
    )


def extract_json(text: str) -> dict | None:
    """Return the first JSON object in ``text`` or ``None`` if none parses."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text
        text = text.rsplit("```", 1)[0]
    start = text.find("{")
    if start == -1:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def request_proposal(
    snippet: str,
    *,
    model: str = LLM,
    temperature: float = DEFAULT_TEMPERATURE,
) -> dict | None:
    """Ask the model for a proposal and return the parsed object (or ``None``)."""
    prompt = build_extraction_prompt(snippet)
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={
            "temperature": temperature,
            "num_predict": 400,
            "num_ctx": 4096,
        },
    )
    raw = response["message"]["content"]
    proposal = extract_json(raw)
    _log(f"raw={raw.strip()[:400]!r}")
    if proposal is None:
        _log("json: FAIL")
    return proposal


def update_relationship(
    relationship: Relationship,
    *,
    target_id: str,
    owner_id: str,
    snippet: str,
    model: str = LLM,
    temperature: float = DEFAULT_TEMPERATURE,
):
    """Extract a proposal from ``snippet`` and apply it, best-effort.

    Returns the :class:`relationship.proposal.ProposalResult` on a committed
    change, or ``None`` when extraction/validation was skipped or rejected.
    Never raises: chat must keep working even if the model or store misbehaves.
    """
    if relationship is None or not snippet.strip():
        return None
    try:
        proposal = request_proposal(snippet, model=model, temperature=temperature)
        if proposal is None:
            return None
        result = relationship.apply_proposal(target_id, proposal, owner_id=owner_id)
    except Exception as exc:  # extraction or validation is best-effort
        _log(f"skipped: {type(exc).__name__}: {exc}")
        logger.debug("relationship proposal skipped", exc_info=True)
        return None

    if result.changed_fields:
        _log(f"applied: changed={result.changed_fields}")
    else:
        _log("applied: no-op")
    return result
