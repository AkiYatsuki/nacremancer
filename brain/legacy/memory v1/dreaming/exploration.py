"""Divergent exploration prompt and structured-output validation.

Exploration is a separate model task from conservative consolidation: it uses
its own prompt and a higher temperature, and its output never becomes
Knowledge. Every proposed Association, Hypothesis, and Open Question must be
traceable to ids that existed in the frozen snapshot; items that cannot be
traced are dropped. A topic with no findings is valid.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import Any

from brain..attribution import (
    UNKNOWN_ATTRIBUTION_CONFIDENCE_CAP,
    collect_attribution_subjects,
    format_attribution,
    normalize_attribution,
    resolve_subject,
)
from brain..dreaming.consolidation import (
    DreamingProposalError,
    _bounded_lines,
    _load_json_object,
    estimate_prompt_tokens,
)
from brain..dreaming.models import (
    Association,
    ExplorationProposal,
    Hypothesis,
    OpenQuestion,
)


def build_exploration_prompt(snapshot: dict[str, Any]) -> str:
    """Build the disciplined, higher-creativity prompt for the Explore phase."""
    events = snapshot.get("events", [])
    memories = snapshot.get("memories", [])
    event_lines = [
        f"- event_id={event.get('id')} | time={event.get('timestamp')} | "
        f"importance={event.get('importance')} | "
        f"{format_attribution(event)} | {event.get('content')}"
        for event in events
    ]
    memory_lines = [
        f"- memory_id={memory.get('id')} | topic={memory.get('topic')} | "
        f"subject={normalize_attribution(memory.get('subject')) or 'unknown'} | "
        f"{memory.get('content')}"
        for memory in memories
        if memory.get("content")
    ]
    prior_questions = [
        item
        for item in snapshot.get("prior_open_questions", [])
        if isinstance(item, dict) and item.get("question")
    ]
    prior_lines = [
        f"- question_id={item.get('id')} | topic={item.get('topic')} | "
        f"{item.get('question')}"
        for item in prior_questions
    ]
    events_block = _bounded_lines(event_lines, 1200, label="events")
    prior_block = _bounded_lines(prior_lines, 250, label="questions")
    data_budget = (
        1500
        - estimate_prompt_tokens(events_block)
        - estimate_prompt_tokens(prior_block)
    )
    memories_block = _bounded_lines(
        memory_lines, max(120, data_budget), label="memories"
    )
    return (
        "You are exploring Ani's experiences during a private dreaming run.\n"
        "Your goal is to discover meaningful connections, generate tentative "
        "explanations, and identify valuable unresolved questions.\n"
        "Be curious and exploratory, but remain grounded in the available evidence.\n"
        "Never summarize or write Knowledge.\n\n"
        "Subject attribution (mandatory):\n"
        "- Ani runs this private process, but not every experience or memory is "
        "about Ani. Keep speaker (who said/wrote it), experiencer (whose "
        "feeling/thought/event it is), actor (who acted), and subject (whose "
        "experience/state a statement describes) distinct.\n"
        "- Use the explicit attribution metadata on each event/memory line. "
        "Quoted speech or first-person pronouns do not by themselves decide the "
        "experiencer. Never swap Ani's experiences with the user's.\n"
        '- Every hypothesis must include subject: "ani", "user", or null if '
        "attribution is unclear or mixed. When the evidence does not support a "
        "subject, use null and keep confidence low rather than guessing aloud.\n\n"
        "Output rules:\n"
        "1. Output ONLY one JSON object with exactly three list keys: "
        "associations, hypotheses, open_questions.\n"
        "2. Use ONLY IDs explicitly provided in the input. Copy each full ID "
        "exactly. Never invent, shorten, or modify an ID.\n"
        "3. IDs may appear in natural-language fields (description, statement, "
        "question, current_hypothesis) when they help identify or reference "
        "specific memories and experiences. Only use exact IDs explicitly "
        "provided in the input. Never invent, modify, shorten, or confuse ID "
        "types. The structured ID fields remain authoritative for "
        "machine-readable relationships and evidence tracking.\n\n"
        "Association rules:\n"
        "4. An Association connects two DIFFERENT existing memories. "
        "source_memory_id and target_memory_id must both be exact memory_id "
        "values from Existing long-term memories. Never use event_id as an "
        "association endpoint.\n"
        "5. Associations describe observable relationships, not necessarily "
        "causal explanations. Look for meaningful contextual, temporal, "
        "behavioral, or thematic connections.\n"
        "6. A connection does not need to have a proven deeper meaning to be "
        "worth recording. You may retain a plausible but uncertain connection "
        "with appropriately low confidence, as long as it is grounded in "
        "specific memories.\n"
        "7. Do not create associations based only on shared words, superficial "
        "similarity, or accidental coincidence. Do not invent a relationship "
        "that is not visible in the memories.\n"
        "8. If explaining why two memories are connected requires an uncertain "
        "interpretation, describe only their observable relationship as an "
        "Association. Put the possible explanation in a separate Hypothesis "
        "when it is worth exploring.\n"
        "9. evidence_event_ids may contain event_id values only.\n\n"
        "Hypothesis rules:\n"
        "10. A Hypothesis is a tentative, context-specific, falsifiable "
        "explanation of something suggested by the experiences. It is not "
        "a fact or a diagnosis.\n"
        "11. You may explore plausible explanations that are not explicitly "
        "stated, provided they are grounded in specific evidence. Clearly "
        "distinguish what was observed from what you are proposing.\n"
        "12. Consider alternative explanations. Do not present one possible "
        "interpretation as the only explanation.\n"
        "13. Put evidence FOR the hypothesis in supporting_evidence_ids and "
        "evidence AGAINST it in contradicting_evidence_ids. Both lists may be "
        "empty when no relevant evidence of that type exists, but a hypothesis "
        "must reference at least one supporting event or related memory.\n"
        "14. supporting_evidence_ids and contradicting_evidence_ids must "
        "contain event_id values only. related_memory_ids must contain "
        "memory_id values only.\n"
        "15. Do NOT make medical or psychological inferences without "
        "concrete supporting evidence from the material. Do not diagnose or "
        "assign stable personality traits. Do not assert unstated motives or "
        "intentions as facts. Tentative, evidence-grounded explanations of "
        "specific situations are allowed.\n\n"
        "Open question rules:\n"
        "16. Keep questions that represent genuinely valuable unresolved "
        "issues, such as a meaningful ambiguity, conflicting evidence, "
        "or an important hypothesis that cannot yet be evaluated.\n"
        "17. Do not generate rhetorical questions, generic curiosity, or "
        "questions merely because some information is missing.\n"
        "18. A question should have potential future value: answering it "
        "should meaningfully improve understanding of an experience, "
        "memory, hypothesis, or relationship.\n"
        "19. Cite related_memory_ids and/or related_evidence_ids. "
        "related_memory_ids must contain memory_id values; "
        "related_evidence_ids must contain event_id values.\n\n"
        "Confidence:\n"
        "20. Confidence must be in [0, 1]. Reflect the strength of the "
        "available evidence, not how interesting or plausible an idea sounds.\n"
        "21. Use lower confidence for indirect or uncertain connections. "
        "A low-confidence candidate is acceptable when it has a concrete "
        "evidential basis. Do not inflate confidence to make an idea appear "
        "more useful.\n"
        "22. Confidence above 0.7 should generally require multiple "
        "independent supporting clues. Do not treat repeated wording as "
        "independent evidence.\n\n"
        "General exploration principles:\n"
        "23. Explore before filtering. Consider more than one interpretation "
        "when the material supports different possibilities.\n"
        "24. Do not force discoveries. Empty lists are valid when the material "
        "contains no meaningful connection, hypothesis, or open question.\n"
        "25. Do not describe any candidate as knowledge, verified, confirmed, "
        "or fact. Do not output extra keys.\n"
        "26. Before answering, check every item's ID types, evidence references, "
        "and confidence. Remove invalid items, but do not discard a meaningful "
        "uncertain candidate merely because it is not conclusive.\n\n"
        "Schema example:\n"
        '{"associations": [{"source_memory_id": "<memory_id>", '
        '"target_memory_id": "<memory_id>", "description": "...", '
        '"confidence": 0.4, "evidence_event_ids": ["<event_id>"], '
        '"topic": "..."}], '
        '"hypotheses": [{"statement": "...", "confidence": 0.4, '
        '"subject": "user", '
        '"supporting_evidence_ids": ["<event_id>"], '
        '"contradicting_evidence_ids": [], '
        '"related_memory_ids": ["<memory_id>"], "topic": "..."}], '
        '"open_questions": [{"question": "...", '
        '"related_memory_ids": ["<memory_id>"], '
        '"related_evidence_ids": ["<event_id>"], '
        '"current_hypothesis": "...", "topic": "..."}]}\n\n'
        f"Prior open questions (may be reactivated by new evidence in the same topic):\n{prior_block}\n\n"
        f"New experience events:\n{events_block}\n\n"
        f"Existing long-term memories:\n{memories_block}\n\n"
        "JSON:"
    )


def _clean_id_list(raw: Any, valid_ids: set[str]) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = [raw]
    if not isinstance(raw, (list, tuple)):
        return ()
    cleaned: list[str] = []
    for value in raw:
        text = str(value).strip()
        if text in valid_ids and text not in cleaned:
            cleaned.append(text)
    return tuple(cleaned)


def _clean_confidence(raw: Any, default: float = 0.5) -> float:
    try:
        value = float(raw)
    except TypeError, ValueError:
        return default
    return max(0.0, min(1.0, value))


def _clean_text(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    return text or None


def _clean_topic(raw: Any) -> str | None:
    return _clean_text(raw)


_ID_HEX_TOKEN = r"[0-9a-fA-F]{8,}"
_ID_PREFIXED_TOKEN = (
    r"(?:mem|memory|event|evt)[_-](?!id\b)[A-Za-z0-9_-]*\d[A-Za-z0-9_-]*"
)
_TOKEN_PATTERN = rf"(?:{_ID_HEX_TOKEN}|{_ID_PREFIXED_TOKEN})"
_ID_TOKEN_RE = re.compile(
    rf"(?<![0-9A-Za-z_])(?:{_ID_HEX_TOKEN}|{_ID_PREFIXED_TOKEN})(?![0-9A-Za-z_])",
    re.IGNORECASE,
)
_SHORT_HEX_TOKEN_RE = re.compile(r"(?<![0-9A-Za-z_])[0-9a-fA-F]{4,7}(?![0-9A-Za-z_])")
_MEMORY_LABEL_RE = re.compile(
    rf"\b(?:memory_id|memory|mem)\b\s*(?:[:=]\s*)?[`'\"(\[]?\s*"
    rf"(?P<token>{_ID_HEX_TOKEN}|{_ID_PREFIXED_TOKEN})",
    re.IGNORECASE,
)
_EVENT_LABEL_RE = re.compile(
    rf"\b(?:event_id|event|evt)\b\s*(?:[:=]\s*)?[`'\"(\[]?\s*"
    rf"(?P<token>{_ID_HEX_TOKEN}|{_ID_PREFIXED_TOKEN})",
    re.IGNORECASE,
)


def _prose_ids_valid(
    text: str | None,
    *,
    valid_memories: set[str],
    valid_events: set[str],
) -> bool:
    """Allow real IDs in prose; reject invented, shortened, or mistyped IDs."""
    if not text:
        return True
    valid = valid_memories | valid_events
    for match in _ID_TOKEN_RE.finditer(text):
        if match.group(0) not in valid:
            return False
    for match in _SHORT_HEX_TOKEN_RE.finditer(text):
        raw_token = match.group(0)
        if raw_token in valid:
            continue
        token = raw_token.lower()
        if any(valid_id.lower().startswith(token) for valid_id in valid):
            return False
    for match in _MEMORY_LABEL_RE.finditer(text):
        token = match.group("token")
        if token not in valid:
            return False
        if token in valid_events and token not in valid_memories:
            return False
    for match in _EVENT_LABEL_RE.finditer(text):
        token = match.group("token")
        if token not in valid:
            return False
        if token in valid_memories and token not in valid_events:
            return False
    return True


def parse_exploration_proposal(
    raw: str | dict[str, Any],
    *,
    valid_memory_ids: Iterable[str],
    valid_event_ids: Iterable[str],
    events: Iterable[dict[str, Any]] | None = None,
    memories: Iterable[dict[str, Any]] | None = None,
) -> ExplorationProposal:
    """Validate exploration output and keep only traceable proposals.

    Top-level JSON/shape errors fail the run. Individual malformed items, items
    with invalid provenance, and duplicates are dropped. The parser only knows
    how to build Association/Hypothesis/OpenQuestion objects, so nothing here
    can ever be promoted to Knowledge.
    """
    obj = _load_json_object(raw)
    valid_memories = {str(memory_id) for memory_id in valid_memory_ids}
    valid_events = {str(event_id) for event_id in valid_event_ids}
    events_by_id = None
    if events is not None:
        events_by_id = {
            str(event.get("id")): event
            for event in events
            if isinstance(event, dict) and event.get("id")
        }
    memories_by_id = None
    if memories is not None:
        memories_by_id = {
            str(memory.get("id")): memory
            for memory in memories
            if isinstance(memory, dict) and memory.get("id")
        }

    for key in ("associations", "hypotheses", "open_questions"):
        if key in obj and not isinstance(obj[key], list):
            raise DreamingProposalError(f"'{key}' must be a list")

    associations: list[Association] = []
    seen_associations: set[tuple[str, str, str]] = set()
    for item in obj.get("associations", []):
        if not isinstance(item, dict):
            continue
        description = _clean_text(item.get("description"))
        if description is None:
            continue
        if not _prose_ids_valid(
            description,
            valid_memories=valid_memories,
            valid_events=valid_events,
        ):
            continue
        source = str(item.get("source_memory_id", "")).strip()
        target = str(item.get("target_memory_id", "")).strip()
        if source not in valid_memories or target not in valid_memories:
            continue
        if source == target:
            continue
        low, high = sorted((source, target))
        dedup = (low, high, " ".join(description.lower().split()))
        if dedup in seen_associations:
            continue
        seen_associations.add(dedup)
        memory_ids = _clean_id_list(item.get("memory_ids", ()), valid_memories)
        for memory_id in (source, target):
            if memory_id not in memory_ids:
                memory_ids += (memory_id,)
        associations.append(
            Association(
                description=description,
                source_memory_id=source,
                target_memory_id=target,
                confidence=_clean_confidence(item.get("confidence", 0.5)),
                memory_ids=memory_ids,
                evidence_event_ids=_clean_id_list(
                    item.get("evidence_event_ids", item.get("evidence_ids", ())),
                    valid_events,
                ),
                topic=_clean_topic(item.get("topic")),
            )
        )

    hypotheses: list[Hypothesis] = []
    seen_hypotheses: set[str] = set()
    for item in obj.get("hypotheses", []):
        if not isinstance(item, dict):
            continue
        statement = _clean_text(item.get("statement", item.get("content")))
        if statement is None:
            continue
        if not _prose_ids_valid(
            statement,
            valid_memories=valid_memories,
            valid_events=valid_events,
        ):
            continue
        normalized = " ".join(statement.lower().split())
        if normalized in seen_hypotheses:
            continue
        supporting = _clean_id_list(
            item.get("supporting_evidence_ids", item.get("supporting_evidence", ())),
            valid_events,
        )
        contradicting = _clean_id_list(
            item.get(
                "contradicting_evidence_ids", item.get("contradicting_evidence", ())
            ),
            valid_events,
        )
        related = _clean_id_list(
            item.get("related_memory_ids", item.get("memory_ids", ())),
            valid_memories,
        )
        if not (supporting or contradicting or related):
            continue
        seen_hypotheses.add(normalized)
        confidence = _clean_confidence(item.get("confidence", 0.5))
        declared_subject = normalize_attribution(item.get("subject"))
        subject = declared_subject
        if events_by_id is not None or memories_by_id is not None:
            supported = collect_attribution_subjects(
                event_ids=(*supporting, *contradicting),
                events_by_id=events_by_id,
                memory_ids=related,
                memories_by_id=memories_by_id,
            )
            resolved, status = resolve_subject(declared_subject, supported)
            if declared_subject is not None and status == "conflict":
                # Do not store a hypothesis that swaps the evidenced subject.
                continue
            if (declared_subject is not None and status == "unsupported") or (
                status == "ambiguous"
            ):
                subject = None
                confidence = min(confidence, UNKNOWN_ATTRIBUTION_CONFIDENCE_CAP)
            else:
                subject = resolved
        hypotheses.append(
            Hypothesis(
                statement=statement,
                confidence=confidence,
                supporting_evidence_ids=supporting,
                contradicting_evidence_ids=contradicting,
                related_memory_ids=related,
                topic=_clean_topic(item.get("topic")),
                subject=subject,
            )
        )

    open_questions: list[OpenQuestion] = []
    seen_questions: set[str] = set()
    for item in obj.get("open_questions", []):
        if not isinstance(item, dict):
            continue
        question = _clean_text(item.get("question", item.get("content")))
        if question is None:
            continue
        current_hypothesis = _clean_text(item.get("current_hypothesis"))
        if not _prose_ids_valid(
            question,
            valid_memories=valid_memories,
            valid_events=valid_events,
        ) or not _prose_ids_valid(
            current_hypothesis,
            valid_memories=valid_memories,
            valid_events=valid_events,
        ):
            continue
        normalized = " ".join(question.lower().split())
        if normalized in seen_questions:
            continue
        related_memories = _clean_id_list(
            item.get("related_memory_ids", item.get("memory_ids", ())),
            valid_memories,
        )
        related_events = _clean_id_list(
            item.get(
                "related_evidence_ids",
                item.get("evidence_event_ids", item.get("evidence_ids", ())),
            ),
            valid_events,
        )
        if not (related_memories or related_events):
            continue
        seen_questions.add(normalized)
        open_questions.append(
            OpenQuestion(
                question=question,
                related_memory_ids=related_memories,
                related_evidence_ids=related_events,
                current_hypothesis=current_hypothesis,
                topic=_clean_topic(item.get("topic")),
            )
        )

    return ExplorationProposal(
        associations=tuple(associations),
        hypotheses=tuple(hypotheses),
        open_questions=tuple(open_questions),
    )


INVALID_HYPOTHESIS_STATUSES = frozenset({"refuted", "abandoned"})


def filter_repeated_invalid_hypotheses(
    proposal: ExplorationProposal,
    prior_hypotheses: Iterable[dict | Hypothesis],
) -> ExplorationProposal:
    """Drop hypotheses already refuted/abandoned unless new evidence arrived."""
    invalid: dict[str, set[str]] = {}
    for item in prior_hypotheses:
        if isinstance(item, Hypothesis):
            status = item.status
            statement = item.statement
            supporting = set(item.supporting_evidence_ids)
        elif isinstance(item, dict):
            status = str(item.get("status") or "")
            statement = str(item.get("statement") or "")
            supporting = {str(v) for v in (item.get("supporting_evidence_ids") or ())}
        else:
            continue
        if status not in INVALID_HYPOTHESIS_STATUSES or not statement.strip():
            continue
        normalized = " ".join(statement.lower().split())
        invalid.setdefault(normalized, set()).update(supporting)
    if not invalid or not proposal.hypotheses:
        return proposal
    kept: list[Hypothesis] = []
    for hypothesis in proposal.hypotheses:
        normalized = " ".join(hypothesis.statement.lower().split())
        if normalized in invalid:
            continue
        kept.append(hypothesis)
    return ExplorationProposal(
        associations=proposal.associations,
        hypotheses=tuple(kept),
        open_questions=proposal.open_questions,
    )
