"""Runtime-facing helpers that turn domain state into prompt text.

Pure helpers with no network or model dependencies (RELATIONSHIP.md §12, §13).
The domain module stays model-independent: callers observe an interaction,
optionally create the record once (§8.1), render only what is known, and run
one dormancy/wake review at the session boundary (§8.2). There is deliberately
no per-message update path.

Rendering must never invent state: an unknown dimension or attitude estimate is
reported as unknown, never coerced to ``0`` or to a fabricated feeling (§3.1,
§4). The persona boundary is respected by describing the persona's internal
state as its own impression, never as the other party's verified feelings (§13).
"""

from __future__ import annotations

from nacremancer.persona import current_name
from nacremancer.relationship.models import ChannelIdentity, RelationshipRecord, Subject


def relationship_context_header(agent_name: str | None = None) -> str:
    """Prefix used when injecting rendered context into a message list."""
    name = agent_name or current_name()
    return f"Relationship context ({name}'s internal impression, not verified facts):"


__all__ = [
    "relationship_context_header",
    "ensure_identity",
    "ensure_record_after_interaction",
    "inject_relationship_context",
    "relationship_context",
    "render_person_profile",
    "render_relationship_context",
    "run_session_boundary",
]

_DIMENSIONS = ("familiarity", "affinity", "trust", "comfort")


def _label(display_name: str | None) -> str:
    return display_name or "the user"


def _number(value: float) -> str:
    """Compact numeric form; a known neutral ``0.0`` renders as ``0``."""
    return f"{value:g}"


def render_relationship_context(
    record: RelationshipRecord | None,
    *,
    display_name: str | None = None,
    agent_name: str | None = None,
) -> str:
    """Render a compact, prompt-sized description of a relationship record.

    With no record, the text states conservatively that no relationship has
    formed yet and must not assume closeness or romance. With a record, only
    known facts are described: assessments by type/status, subjective
    dimensions that have a value, and an attitude estimate framed as the
    persona's belief. Unknown dimensions are listed as unknown, never rendered
    as zero.
    """
    name = _label(display_name)
    agent = agent_name or current_name()

    if record is None:
        return (
            f"No relationship between {agent} and {name} has formed yet. "
            f"Treat {name} as someone {agent} is still getting to know: do not "
            "assume closeness, romance, or any established bond. Do not "
            "invent feelings, familiarity, a shared past, a meeting story, "
            "or prior conversations that are not in this context."
        )

    lines = [
        (
            f"{agent}'s current relationship context with {name} "
            "(internal impression, not verified facts):"
        )
    ]

    # -- assessments by registered type id + lifecycle status (§5, §6) -----
    if record.assessments:
        rendered = ", ".join(
            f"{assessment.type_id} ({assessment.status})"
            for assessment in record.assessments
        )
        lines.append(f"- Assessments: {rendered}")
    else:
        lines.append("- Assessments: none established yet")

    # -- the persona's subjective dimensions (§3) --------------------------
    state = record.subjective_state
    known: list[str] = []
    unknown: list[str] = []
    for dimension in _DIMENSIONS:
        value = getattr(state, dimension)
        if value is None:
            unknown.append(dimension)
        else:
            known.append(f"{dimension} {_number(value)}")

    if known:
        lines.append(f"- {agent}'s known feelings: " + ", ".join(known))
    if unknown:
        lines.append(
            "- Unknown feelings (do not assume a value): " + ", ".join(unknown)
        )

    # -- the persona's estimate of the target's attitude (§4) --------------
    attitude = record.other_attitude_estimate
    if attitude is not None and attitude.estimate != "unknown":
        lines.append(
            f"- {agent}'s belief about how {name} regards {agent}: "
            f"{attitude.estimate} (an estimate, not the target's verified state)"
        )
    else:
        lines.append(f"- {agent}'s belief about how {name} regards {agent}: unknown")

    lines.append(
        f"These are {agent}'s internal feelings and estimates, not the target's "
        "confirmed state; do not present them as mutual facts or assert any "
        "relationship type that is not listed above. Do not invent a shared "
        "past or conversations beyond what is listed."
    )
    return "\n".join(lines)


def render_person_profile(
    profile,
    record: RelationshipRecord | None,
    *,
    display_name: str | None = None,
    agent_name: str | None = None,
) -> str:
    """Render a Person Profile for the stable prompt prefix.

    Free-form Dreaming sections are composed with the structured relationship
    state from the same Markdown file.  The relationship section body is not
    rendered separately so the front-matter state cannot be duplicated or
    contradicted in the prompt.
    """
    sections = profile.as_prompt_sections()
    parts = [f"[Person Profile: {profile.person_id}]"]
    for heading in ("Understanding", "Accumulated Context", "Interaction Guidance"):
        content = (sections.get(heading) or "").strip()
        if content:
            parts.append(f"## {heading}\n{content}")
    parts.append(
        render_relationship_context(
            record, display_name=display_name, agent_name=agent_name
        )
    )
    return "\n\n".join(parts)


def ensure_identity(
    rel,
    *,
    owner_id: str,
    target_id: str,
    target_kind: str = "human",
    platform: str = "local",
    external_id: str | None = None,
) -> None:
    """Idempotently upsert the owner and target subjects.

    This only creates subjects, never a relationship record (§8.1). An optional
    channel alias is attached to the target when ``external_id`` is given;
    existing aliases are preserved.
    """
    if rel.get_subject(owner_id) is None:
        rel.upsert_subject(Subject(id=owner_id, kind="agent"))

    target = rel.get_subject(target_id)
    if target is None:
        aliases = (
            [ChannelIdentity(platform=platform, external_id=external_id)]
            if external_id is not None
            else []
        )
        rel.upsert_subject(Subject(id=target_id, kind=target_kind, aliases=aliases))
        return

    if external_id is not None:
        alias = ChannelIdentity(platform=platform, external_id=external_id)
        if alias not in target.aliases:
            rel.add_alias(target_id, alias)


def ensure_record_after_interaction(
    rel,
    *,
    owner_id: str,
    target_id: str,
) -> RelationshipRecord:
    """Create the durable record once, after meaningful direct interaction.

    Callers invoke this only after a real exchange that provides relational
    evidence (§8.1); merely knowing a name is not enough. Both subjects must
    already exist. ``create_record`` is idempotent, so repeated calls return
    the same record.
    """
    return rel.create_record(owner_id, target_id)


def relationship_context(
    rel,
    *,
    target_id: str,
    owner_id: str | None = None,
    display_name: str | None = None,
    agent_name: str | None = None,
) -> str:
    """Load the record (if any) and render it; never creates anything.

    Returns the conservative no-record text when no record exists, so a fresh
    or unknown target is never described as close or romantic.
    """
    record = rel.get_record(target_id, owner_id)
    return render_relationship_context(
        record, display_name=display_name, agent_name=agent_name
    )


def _latest_user_index(messages: list[dict]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "user":
            return index
    return None


def _latest_assistant_index(messages: list[dict]) -> int | None:
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            return index
    return None


def inject_relationship_context(
    messages: list[dict],
    context: str,
    *,
    agent_name: str | None = None,
) -> list[dict]:
    """Return a new message list carrying ``context`` without breaking roles.

    This model's chat template requires strict ``user``/``assistant``
    alternation and only allows an initial system message
    (``doc/KnownPitfalls.md`` #1, #2), so a standalone section cannot be added.
    The block is fused into the **latest assistant turn** — the one immediately
    before the current user message, the same volatile tail ``inject_recall``
    already uses.

    It used to go into the earliest assistant turn, on the theory that a stable
    position keeps the prompt append-only between relationship changes. That
    only holds while the record is stable; in practice it changes almost every
    turn (10 of 11 turns in one measured session), and a change in the *first*
    assistant turn invalidates every token after it. The whole prompt was then
    re-prefilled each turn: measured on ``my-rocinante`` (``num_ctx=4096``),
    prefill grew 1.7 s → 17.4 s as the prompt grew 1.4k → 3.6k tokens, and the
    reply's first sentence arrived up to 18 s after the user spoke. On the
    tail, a change re-prefills the tail only — and because recall already
    rewrites that same message every turn, the move adds no new re-prefill.

    Without an assistant turn before the current user (for example the opening
    greeting), nothing is injected so the seed stays byte-for-byte stable.
    The input list is left untouched, and injecting the same context twice is
    a no-op after the first call.
    """
    payload = f"{relationship_context_header(agent_name)}\n{context}".strip()
    result = [dict(message) for message in messages]

    for message in result:
        content = message.get("content")
        if isinstance(content, str) and payload in content:
            return result

    user_index = _latest_user_index(result)
    carrier = _latest_assistant_index(result)
    if carrier is None or user_index is None or carrier > user_index:
        return result

    prior = result[carrier].get("content")
    result[carrier]["content"] = (
        f"{prior}\n\n{payload}" if isinstance(prior, str) and prior else payload
    )
    return result


def run_session_boundary(
    rel,
    target_ids,
    *,
    owner_id: str | None = None,
    interacted: bool = True,
    now=None,
    dormant_after_seconds: float | None = None,
):
    """Thin, single entry point for the session-boundary cadence (§8.2).

    Calls ``on_session_boundary`` exactly once. This is the only boundary hook;
    there is no per-message update function.
    """
    return rel.on_session_boundary(
        target_ids,
        owner_id=owner_id,
        interacted=interacted,
        now=now,
        dormant_after_seconds=dormant_after_seconds,
    )
