"""Active retrieval, bounded reflection and confidence evaluation.

Verification is deliberately separate from consolidation and exploration:

* It never writes Knowledge. Its only outputs are updated Hypothesis records,
  VerificationRound audit records, and Open Questions when a hypothesis cannot
  be settled.
* Each round retrieves relevant snapshot memories/events and explicitly looks
  for both supporting and contradicting evidence.
* Reflection is bounded by a hard :class:`ReflectionBudget` covering rounds,
  model calls, estimated tokens and elapsed time.
* Confidence is derived from evidence diversity (sources, dates, prediction
  validation, counter-evidence) and is monotonic: repeating the same evidence
  or generating the same hypothesis again cannot raise it.
"""

from __future__ import annotations

import re
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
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
)
from brain..dreaming.exploration import (
    _clean_confidence,
    _clean_id_list,
    _clean_text,
    _prose_ids_valid,
)
from brain..dreaming.models import (
    EvidenceProfile,
    Hypothesis,
    OpenQuestion,
    VerificationOutcome,
    VerificationRound,
)

DEFAULT_REFLECTION_MIN_ROUNDS = 3
DEFAULT_REFLECTION_MAX_ROUNDS = 5
DEFAULT_REFLECTION_MAX_CALLS = 20
DEFAULT_REFLECTION_MAX_PROMPT_TOKENS = 8000
DEFAULT_REFLECTION_MAX_COMPLETION_TOKENS = 4000
DEFAULT_REFLECTION_MAX_SECONDS = 120.0
DEFAULT_VERIFICATION_MAX_TOKENS = 600
DEFAULT_RETRIEVED_MEMORY_LIMIT = 5
DEFAULT_RETRIEVED_EVENT_LIMIT = 8
OPEN_QUESTION_CONFIDENCE_CAP = 0.3

_ALLOWED_DECISIONS = {
    "support",
    "refute",
    "revise",
    "abandon",
    "keep",
    "open_question",
}
_DECISION_ALIASES = {
    "confirm": "support",
    "supported": "support",
    "reject": "refute",
    "contradict": "refute",
    "contradicted": "refute",
    "weaken": "refute",
    "modify": "revise",
    "revised": "revise",
    "drop": "abandon",
    "discard": "abandon",
    "abandoned": "abandon",
    "unresolved": "open_question",
    "uncertain": "open_question",
    "question": "open_question",
    "pass": "keep",
    "retain": "keep",
}

_TOKEN_RE = re.compile(r"[a-z0-9_]+|[\u4e00-\u9fff]+", re.IGNORECASE)
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "has",
    "have",
    "he",
    "her",
    "his",
    "in",
    "is",
    "it",
    "its",
    "may",
    "might",
    "of",
    "on",
    "or",
    "she",
    "that",
    "the",
    "their",
    "them",
    "they",
    "this",
    "to",
    "was",
    "were",
    "will",
    "with",
    "user",
}


def estimate_tokens(text: str) -> int:
    """Cheap deterministic token estimate for budget enforcement."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


@dataclass
class ReflectionBudget:
    """Hard limits shared by all hypotheses in one Dreaming run."""

    min_rounds: int = DEFAULT_REFLECTION_MIN_ROUNDS
    max_rounds: int = DEFAULT_REFLECTION_MAX_ROUNDS
    max_calls: int = DEFAULT_REFLECTION_MAX_CALLS
    max_prompt_tokens: int = DEFAULT_REFLECTION_MAX_PROMPT_TOKENS
    max_completion_tokens: int = DEFAULT_REFLECTION_MAX_COMPLETION_TOKENS
    max_seconds: float = DEFAULT_REFLECTION_MAX_SECONDS
    clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    calls: int = field(default=0, init=False)
    prompt_tokens: int = field(default=0, init=False)
    completion_tokens: int = field(default=0, init=False)
    started_at: float = field(default=0.0, init=False)

    def __post_init__(self) -> None:
        if self.min_rounds < 0:
            raise ValueError("min_rounds must be non-negative")
        if self.max_rounds < 1:
            raise ValueError("max_rounds must be positive")
        if self.min_rounds > self.max_rounds:
            raise ValueError("min_rounds cannot exceed max_rounds")
        self.started_at = float(self.clock())

    def fresh(self) -> "ReflectionBudget":
        """Copy configuration with reset usage counters (one copy per run)."""
        return ReflectionBudget(
            min_rounds=self.min_rounds,
            max_rounds=self.max_rounds,
            max_calls=self.max_calls,
            max_prompt_tokens=self.max_prompt_tokens,
            max_completion_tokens=self.max_completion_tokens,
            max_seconds=self.max_seconds,
            clock=self.clock,
        )

    def elapsed(self) -> float:
        return max(0.0, float(self.clock()) - self.started_at)

    def exhausted_reason(self) -> str | None:
        if self.calls >= self.max_calls:
            return "max_calls"
        if self.prompt_tokens >= self.max_prompt_tokens:
            return "max_prompt_tokens"
        if self.completion_tokens >= self.max_completion_tokens:
            return "max_completion_tokens"
        if self.elapsed() >= self.max_seconds:
            return "max_seconds"
        return None

    def can_call(
        self,
        prompt_tokens: int = 0,
        *,
        completion_tokens: int = 0,
    ) -> bool:
        if self.exhausted_reason() is not None:
            return False
        if self.prompt_tokens + max(0, prompt_tokens) > self.max_prompt_tokens:
            return False
        if (
            self.completion_tokens + max(0, completion_tokens)
            > self.max_completion_tokens
        ):
            return False
        return True

    def record_call(self, *, prompt_tokens: int, completion_tokens: int) -> None:
        self.calls += 1
        self.prompt_tokens += max(0, int(prompt_tokens))
        self.completion_tokens += max(0, int(completion_tokens))

    def as_dict(self) -> dict[str, Any]:
        return {
            "min_rounds": self.min_rounds,
            "max_rounds": self.max_rounds,
            "max_calls": self.max_calls,
            "max_prompt_tokens": self.max_prompt_tokens,
            "max_completion_tokens": self.max_completion_tokens,
            "max_seconds": self.max_seconds,
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "elapsed_seconds": round(self.elapsed(), 6),
        }


@dataclass(frozen=True)
class VerificationDecision:
    """Parsed model output for one reflection round."""

    decision: str
    confidence: float = 0.5
    statement: str | None = None
    supporting_evidence_ids: tuple[str, ...] = ()
    contradicting_evidence_ids: tuple[str, ...] = ()
    related_memory_ids: tuple[str, ...] = ()
    question: str | None = None
    rationale: str | None = None
    continue_reflection: bool = False
    prediction_validated: bool = False
    search_query: str | None = None
    counter_query: str | None = None
    subject: str | None = None
    subject_declared: bool = False


def _clean_bool(raw: Any) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        return raw.strip().lower() in {"true", "1", "yes", "y"}
    return bool(raw) if isinstance(raw, (int, float)) else False


def _normalize_decision(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    decision = raw.strip().lower().replace("-", "_").replace(" ", "_")
    decision = _DECISION_ALIASES.get(decision, decision)
    return decision if decision in _ALLOWED_DECISIONS else None


def parse_verification_decision(
    raw: str | dict[str, Any],
    *,
    valid_memory_ids: Iterable[str],
    valid_event_ids: Iterable[str],
) -> VerificationDecision:
    """Strictly validate one reflection round.

    Top-level JSON/shape errors fail the run. Invalid prose IDs are dropped
    rather than persisted: the caller falls back to the current statement and
    ignores an unsafe question/rationale.
    """
    obj = _load_json_object(raw)
    decision = _normalize_decision(obj.get("decision"))
    if decision is None:
        raise DreamingProposalError("verification decision is missing or invalid")

    valid_memories = {str(item) for item in valid_memory_ids}
    valid_events = {str(item) for item in valid_event_ids}

    statement = _clean_text(obj.get("statement", obj.get("current_hypothesis")))
    if statement is not None and not _prose_ids_valid(
        statement,
        valid_memories=valid_memories,
        valid_events=valid_events,
    ):
        statement = None

    question = _clean_text(obj.get("question"))
    if question is not None and not _prose_ids_valid(
        question,
        valid_memories=valid_memories,
        valid_events=valid_events,
    ):
        question = None

    rationale = _clean_text(obj.get("rationale"))
    if rationale is not None and not _prose_ids_valid(
        rationale,
        valid_memories=valid_memories,
        valid_events=valid_events,
    ):
        rationale = None

    search_query = _clean_text(obj.get("search_query"))
    if search_query is not None and not _prose_ids_valid(
        search_query,
        valid_memories=valid_memories,
        valid_events=valid_events,
    ):
        search_query = None

    counter_query = _clean_text(obj.get("counter_query"))
    if counter_query is not None and not _prose_ids_valid(
        counter_query,
        valid_memories=valid_memories,
        valid_events=valid_events,
    ):
        counter_query = None

    return VerificationDecision(
        decision=decision,
        confidence=_clean_confidence(obj.get("confidence", 0.5)),
        statement=statement,
        supporting_evidence_ids=_clean_id_list(
            obj.get("supporting_evidence_ids", obj.get("supporting_evidence", ())),
            valid_events,
        ),
        contradicting_evidence_ids=_clean_id_list(
            obj.get(
                "contradicting_evidence_ids", obj.get("contradicting_evidence", ())
            ),
            valid_events,
        ),
        related_memory_ids=_clean_id_list(
            obj.get("related_memory_ids", obj.get("memory_ids", ())),
            valid_memories,
        ),
        question=question,
        rationale=rationale,
        continue_reflection=_clean_bool(obj.get("continue_reflection", False)),
        prediction_validated=_clean_bool(obj.get("prediction_validated", False)),
        search_query=search_query,
        counter_query=counter_query,
        subject=(
            normalize_attribution(obj.get("subject")) if "subject" in obj else None
        ),
        subject_declared="subject" in obj,
    )


def _text_tokens(text: str | None) -> set[str]:
    if not text:
        return set()
    tokens: set[str] = set()
    for match in _TOKEN_RE.finditer(text.lower()):
        token = match.group(0)
        if token.isascii():
            if len(token) < 2 or token in _STOPWORDS:
                continue
            tokens.add(token)
        else:
            if len(token) == 1:
                tokens.add(token)
            else:
                tokens.update(
                    token[index : index + 2] for index in range(len(token) - 1)
                )
    return tokens


def _item_text(item: dict[str, Any]) -> str:
    keywords = item.get("keywords", ())
    if isinstance(keywords, (list, tuple)):
        keywords_text = " ".join(str(word) for word in keywords)
    else:
        keywords_text = str(keywords or "")
    return " ".join(
        str(part)
        for part in (
            item.get("content"),
            item.get("topic"),
            keywords_text,
            item.get("with_whom"),
        )
        if part
    )


def retrieve_evidence(
    snapshot: dict[str, Any],
    *,
    statement: str,
    supporting_evidence_ids: Iterable[str] = (),
    contradicting_evidence_ids: Iterable[str] = (),
    related_memory_ids: Iterable[str] = (),
    query: str = "",
    memory_limit: int = DEFAULT_RETRIEVED_MEMORY_LIMIT,
    event_limit: int = DEFAULT_RETRIEVED_EVENT_LIMIT,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Lexically retrieve relevant snapshot items, always keeping cited ids."""
    terms = _text_tokens(f"{statement} {query}")
    support = {str(item) for item in supporting_evidence_ids}
    contradict = {str(item) for item in contradicting_evidence_ids}
    cited_events = support | contradict
    cited_memories = {str(item) for item in related_memory_ids}

    scored_memories: list[tuple[int, str, dict[str, Any]]] = []
    for memory in snapshot.get("memories", []):
        if not isinstance(memory, dict):
            continue
        memory_id = str(memory.get("id", ""))
        score = len(terms & _text_tokens(_item_text(memory)))
        if memory_id in cited_memories:
            score += 10
        if score <= 0:
            continue
        scored_memories.append((score, memory_id, memory))
    scored_memories.sort(key=lambda item: (-item[0], item[1]))
    retrieved_memories = [item[2] for item in scored_memories[:memory_limit]]

    scored_events: list[tuple[int, str, dict[str, Any]]] = []
    for event in snapshot.get("events", []):
        if not isinstance(event, dict):
            continue
        event_id = str(event.get("id", ""))
        event_terms = _text_tokens(_item_text(event))
        score = len(terms & event_terms)
        if event_id in cited_events:
            score += 10
        if score <= 0:
            continue
        scored_events.append((score, event_id, event))
    scored_events.sort(key=lambda item: (-item[0], item[1]))
    retrieved_events = [item[2] for item in scored_events[:event_limit]]
    return retrieved_memories, retrieved_events


def build_verification_prompt(
    snapshot: dict[str, Any],
    hypothesis: Hypothesis,
    *,
    round_index: int,
    min_rounds: int,
    max_rounds: int,
    retrieved_memories: Sequence[dict[str, Any]],
    retrieved_events: Sequence[dict[str, Any]],
    previous_rounds: Sequence[VerificationRound] = (),
) -> str:
    """Build the reflective prompt for one round on one hypothesis."""
    events = snapshot.get("events", [])
    memories = snapshot.get("memories", [])
    retrieved_memory_ids = {
        str(item.get("id")) for item in retrieved_memories if item.get("id")
    }
    retrieved_event_ids = {
        str(item.get("id")) for item in retrieved_events if item.get("id")
    }
    all_event_lines = [
        f"- event_id={event.get('id')} | source={event.get('source_id')} | "
        f"time={event.get('timestamp')} | {format_attribution(event)} | "
        f"{event.get('content')}"
        for event in events
    ]
    all_memory_lines = [
        f"- memory_id={memory.get('id')} | time={memory.get('happened_at')} | "
        f"topic={memory.get('topic')} | "
        f"subject={normalize_attribution(memory.get('subject')) or 'unknown'} | "
        f"{memory.get('content')}"
        for memory in memories
        if memory.get("content")
    ]
    retrieved_event_lines = [
        f"- event_id={event.get('id')} | source={event.get('source_id')} | "
        f"time={event.get('timestamp')} | {format_attribution(event)} | "
        f"{event.get('content')}"
        for event in retrieved_events
    ]
    retrieved_memory_lines = [
        f"- memory_id={memory.get('id')} | time={memory.get('happened_at')} | "
        f"topic={memory.get('topic')} | "
        f"subject={normalize_attribution(memory.get('subject')) or 'unknown'} | "
        f"{memory.get('content')}"
        for memory in retrieved_memories
    ]
    previous_lines = [
        f"- round {round_.round_index + 1}: decision={round_.decision} | "
        f"confidence={round_.confidence:.2f} | statement={round_.statement}"
        for round_ in previous_rounds
    ]
    events_block = _bounded_lines(all_event_lines, 900, label="events")
    memories_block = _bounded_lines(all_memory_lines, 900, label="memories")
    retrieved_events_block = _bounded_lines(
        retrieved_event_lines, 250, label="retrieved events"
    )
    retrieved_memories_block = _bounded_lines(
        retrieved_memory_lines, 250, label="retrieved memories"
    )
    previous_block = "\n".join(previous_lines) if previous_lines else "(none)"
    return (
        "You are verifying a tentative Hypothesis during Ani's private dreaming "
        "run. Reflect carefully and actively search the snapshot for BOTH "
        "supporting evidence and counter-evidence.\n\n"
        "Subject attribution (mandatory):\n"
        "- Keep speaker, experiencer, actor, and subject distinct; they are not "
        "identical. Use the explicit attribution metadata on each line.\n"
        "- Quoted speech or first-person pronouns do not decide the experiencer. "
        "Never swap Ani's and the user's experiences when retaining or revising.\n"
        '- Output subject ("ani", "user", or null when unclear). If the '
        "evidence does not support a subject, use null and lower confidence.\n\n"
        "Hypothesis under review:\n"
        f"- hypothesis_id={hypothesis.id}\n"
        f"- statement={hypothesis.statement}\n"
        f"- subject={hypothesis.subject}\n"
        f"- current_confidence={hypothesis.confidence:.2f}\n"
        f"- topic={hypothesis.topic}\n"
        f"- initial_supporting_evidence_ids="
        f"{list(hypothesis.supporting_evidence_ids)}\n"
        f"- initial_contradicting_evidence_ids="
        f"{list(hypothesis.contradicting_evidence_ids)}\n"
        f"- initial_related_memory_ids={list(hypothesis.related_memory_ids)}\n\n"
        f"Reflection round: {round_index + 1} "
        f"(target {min_rounds}-{max_rounds} rounds, hard budget enforced)\n\n"
        "Rules:\n"
        "1. Output ONLY one JSON object with keys: decision, statement, "
        "confidence, subject, supporting_evidence_ids, contradicting_evidence_ids, "
        "related_memory_ids, question, rationale, continue_reflection, "
        "prediction_validated, search_query, counter_query.\n"
        "2. decision must be one of: support, refute, revise, abandon, keep, "
        "open_question.\n"
        "3. Use ONLY IDs explicitly provided in the input. Copy full IDs "
        "exactly. IDs may appear in statement/question/rationale when exact; "
        "never invent, shorten, modify, or confuse ID types.\n"
        "4. supporting_evidence_ids and contradicting_evidence_ids must contain "
        "event_id values only. related_memory_ids must contain memory_id values "
        "only. Never cite event_id as a memory or memory_id as an event.\n"
        "5. Look for counter-evidence, not only confirmation. A counter-example "
        "must lower confidence, revise the statement, or justify abandoning the "
        "hypothesis. Do not force a conclusion.\n"
        "6. Confidence must reflect evidence strength: multiple independent "
        "sources, observations on distinct dates, prediction validation by a "
        "new observation, absence of counter-evidence, and evidence "
        "independence. Repeated generation or repeated wording is NOT new "
        "evidence and must not raise confidence.\n"
        "7. prediction_validated may be true only when a supporting event not "
        "already in the initial evidence validates an earlier prediction.\n"
        "8. If the hypothesis cannot be verified with the available evidence, "
        "choose decision=open_question and provide a concrete, future-valuable "
        "question in the question field. Do not present a guess as a fact.\n"
        "9. Do not make medical or psychological diagnoses or infer unstated "
        "motives without concrete evidence. Do not write Knowledge.\n"
        "10. search_query and counter_query may be provided to steer retrieval "
        "in the next round. continue_reflection may be true only if another "
        "round could add genuinely new evidence or interpretation.\n\n"
        "Schema example:\n"
        '{"decision": "revise", "statement": "...", "confidence": 0.35, '
        '"subject": "user", '
        '"supporting_evidence_ids": ["<event_id>"], '
        '"contradicting_evidence_ids": ["<event_id>"], '
        '"related_memory_ids": ["<memory_id>"], "question": null, '
        '"rationale": "brief evidence-based reasoning", '
        '"continue_reflection": true, "prediction_validated": false, '
        '"search_query": "next supporting search terms", '
        '"counter_query": "next counter-evidence search terms"}\n\n'
        f"Retrieved for this round — events:\n{retrieved_events_block}\n\n"
        f"Retrieved for this round — memories:\n{retrieved_memories_block}\n\n"
        f"Previous rounds:\n{previous_block}\n\n"
        "All snapshot events (IDs available for exact citation):\n"
        f"{events_block}\n\n"
        "All snapshot memories (IDs available for exact citation):\n"
        f"{memories_block}\n\n"
        "Retrieved ids this round: "
        f"events={sorted(retrieved_event_ids)} "
        f"memories={sorted(retrieved_memory_ids)}\n\n"
        "JSON:"
    )


def _merge_ids(
    existing: Iterable[str],
    added: Iterable[str],
    valid_ids: set[str],
) -> tuple[str, ...]:
    merged: list[str] = []
    for item in (*existing, *added):
        text = str(item)
        if text in valid_ids and text not in merged:
            merged.append(text)
    return tuple(merged)


def build_evidence_profile(
    snapshot: dict[str, Any],
    *,
    supporting_evidence_ids: Iterable[str],
    contradicting_evidence_ids: Iterable[str],
    related_memory_ids: Iterable[str],
    prediction_validated: bool = False,
    initial_supporting_evidence_ids: Iterable[str] = (),
) -> EvidenceProfile:
    """Summarize evidence diversity from the frozen snapshot."""
    events = {
        str(event.get("id")): event
        for event in snapshot.get("events", [])
        if isinstance(event, dict) and event.get("id")
    }
    memories = {
        str(memory.get("id")): memory
        for memory in snapshot.get("memories", [])
        if isinstance(memory, dict) and memory.get("id")
    }
    support_ids = [str(item) for item in supporting_evidence_ids]
    contradict_ids = [str(item) for item in contradicting_evidence_ids]
    related_ids = [str(item) for item in related_memory_ids]
    initial_support = {str(item) for item in initial_supporting_evidence_ids}

    support_events = [events[item] for item in support_ids if item in events]
    counter_events = [events[item] for item in contradict_ids if item in events]
    related_memories = [memories[item] for item in related_ids if item in memories]

    sources: set[str] = set()
    dates: set[str] = set()
    if support_events:
        for event in support_events:
            source = str(event.get("source_id") or f"event:{event.get('id')}")
            sources.add(source)
            timestamp = str(event.get("timestamp") or "")
            if timestamp:
                dates.add(timestamp[:10])
    else:
        for memory in related_memories:
            sources.add(f"memory:{memory.get('id')}")
            timestamp = str(
                memory.get("happened_at") or memory.get("recorded_at") or ""
            )
            if timestamp:
                dates.add(timestamp[:10])

    new_support = any(
        item in events and item not in initial_support for item in support_ids
    )
    return EvidenceProfile(
        source_count=len(sources),
        independent_sources=tuple(sorted(sources)),
        distinct_dates=tuple(sorted(dates)),
        temporal_repetition=len(dates) >= 2,
        counter_evidence_count=len(counter_events),
        has_counter_evidence=bool(counter_events)
        or (bool(contradict_ids) and not events),
        supporting_event_count=len(support_events),
        related_memory_count=len(related_memories),
        prediction_validated=bool(prediction_validated and new_support),
    )


def _profile_improved(
    previous: EvidenceProfile | None,
    current: EvidenceProfile,
) -> bool:
    if previous is None:
        return True
    if current.supporting_event_count > previous.supporting_event_count:
        return True
    if current.source_count > previous.source_count:
        return True
    if len(current.distinct_dates) > len(previous.distinct_dates):
        return True
    if current.prediction_validated and not previous.prediction_validated:
        return True
    if current.related_memory_count > previous.related_memory_count:
        return True
    return False


def compute_confidence(
    previous_confidence: float,
    *,
    decision: str,
    model_confidence: float,
    profile: EvidenceProfile,
    previous_profile: EvidenceProfile | None = None,
) -> float:
    """Derive confidence from evidence diversity with anti-inflation guards."""
    if profile.supporting_event_count == 0 and profile.related_memory_count == 0:
        base = 0.1
    else:
        base = 0.2
        base += min(0.2, 0.1 * profile.supporting_event_count)
        base += min(0.2, 0.1 * max(0, profile.source_count - 1))
        if profile.temporal_repetition:
            base += 0.1
        if profile.prediction_validated:
            base += 0.1
        if profile.related_memory_count:
            base += 0.05
        if profile.source_count <= 1:
            base = min(base, 0.55)
        if profile.source_count <= 1 and profile.supporting_event_count > 1:
            base = min(base, 0.5)
    if profile.has_counter_evidence:
        base -= min(0.4, 0.15 * max(1, profile.counter_evidence_count))
        base = min(base, 0.45)
    base = max(0.0, min(1.0, base))

    confidence = min(base, max(0.0, min(1.0, float(model_confidence))))
    if decision == "abandon":
        confidence = min(confidence, 0.1)
    elif decision == "refute":
        confidence = min(confidence, max(0.05, previous_confidence - 0.15))
    elif decision == "open_question":
        confidence = min(confidence, OPEN_QUESTION_CONFIDENCE_CAP)

    if previous_profile is not None and not _profile_improved(
        previous_profile, profile
    ):
        confidence = min(confidence, previous_confidence)
    return round(max(0.0, min(1.0, confidence)), 4)


def _resolve_final_state(
    *,
    last_decision: str | None,
    last_question: str | None,
    current_statement: str,
    confidence: float,
    stopped_by_budget: bool,
) -> tuple[str, str | None]:
    if last_decision == "abandon":
        return "abandoned", None
    if last_decision == "refute":
        return ("refuted" if confidence <= 0.2 else "weakened"), None
    if last_decision == "revise":
        return "revised", None
    if last_decision == "support":
        return "supported", None
    if last_decision == "open_question":
        return "open_question", last_question or (
            f"Can the hypothesis be verified: {current_statement}"
        )
    if last_decision == "keep" and not stopped_by_budget:
        return "proposed", None
    return "open_question", last_question or (
        f"Can the hypothesis be verified: {current_statement}"
    )


def verify_hypotheses(
    hypotheses: Sequence[Hypothesis],
    *,
    snapshot: dict[str, Any],
    ask: Callable[[str], str],
    budget: ReflectionBudget,
    max_completion_per_call: int = DEFAULT_VERIFICATION_MAX_TOKENS,
    now: Callable[[], str] | None = None,
) -> VerificationOutcome:
    """Run bounded multi-round verification for all proposed hypotheses."""
    valid_memory_ids = {
        str(memory.get("id"))
        for memory in snapshot.get("memories", [])
        if isinstance(memory, dict) and memory.get("id")
    }
    valid_event_ids = {
        str(event.get("id"))
        for event in snapshot.get("events", [])
        if isinstance(event, dict) and event.get("id")
    }
    rounds: list[VerificationRound] = []
    updated_hypotheses: list[Hypothesis] = []
    open_questions: list[OpenQuestion] = []
    budget_exhausted = False
    stopped_reason: str | None = None

    events_by_id = {
        str(event.get("id")): event
        for event in snapshot.get("events", [])
        if isinstance(event, dict) and event.get("id")
    }
    memories_by_id = {
        str(memory.get("id")): memory
        for memory in snapshot.get("memories", [])
        if isinstance(memory, dict) and memory.get("id")
    }

    for hypothesis in hypotheses:
        current_statement = hypothesis.statement
        current_confidence = hypothesis.confidence
        current_subject = hypothesis.subject
        support_ids = list(hypothesis.supporting_evidence_ids)
        contradict_ids = list(hypothesis.contradicting_evidence_ids)
        related_ids = list(hypothesis.related_memory_ids)
        previous_profile: EvidenceProfile | None = None
        last_decision: str | None = None
        last_question: str | None = None
        search_query = ""
        counter_query = ""
        hypothesis_rounds: list[VerificationRound] = []
        stopped_by_budget = False
        round_index = 0

        while round_index < budget.max_rounds:
            current_hypothesis = replace(
                hypothesis,
                statement=current_statement,
                confidence=current_confidence,
                subject=current_subject,
                supporting_evidence_ids=tuple(support_ids),
                contradicting_evidence_ids=tuple(contradict_ids),
                related_memory_ids=tuple(related_ids),
            )
            retrieved_memories, retrieved_events = retrieve_evidence(
                snapshot,
                statement=current_statement,
                supporting_evidence_ids=support_ids,
                contradicting_evidence_ids=contradict_ids,
                related_memory_ids=related_ids,
                query=f"{search_query} {counter_query}",
            )
            prompt = build_verification_prompt(
                snapshot,
                current_hypothesis,
                round_index=round_index,
                min_rounds=budget.min_rounds,
                max_rounds=budget.max_rounds,
                retrieved_memories=retrieved_memories,
                retrieved_events=retrieved_events,
                previous_rounds=hypothesis_rounds,
            )
            prompt_tokens = estimate_tokens(prompt)
            if not budget.can_call(
                prompt_tokens,
                completion_tokens=max_completion_per_call,
            ):
                budget_exhausted = True
                stopped_by_budget = True
                stopped_reason = budget.exhausted_reason() or "max_prompt_tokens"
                break
            raw = ask(prompt)
            budget.record_call(
                prompt_tokens=prompt_tokens,
                completion_tokens=estimate_tokens(raw),
            )
            decision = parse_verification_decision(
                raw,
                valid_memory_ids=valid_memory_ids,
                valid_event_ids=valid_event_ids,
            )

            support_ids_merged = _merge_ids(
                support_ids, decision.supporting_evidence_ids, valid_event_ids
            )
            contradict_ids_merged = _merge_ids(
                contradict_ids,
                decision.contradicting_evidence_ids,
                valid_event_ids,
            )
            related_ids_merged = _merge_ids(
                related_ids, decision.related_memory_ids, valid_memory_ids
            )
            if decision.statement is not None:
                current_statement = decision.statement
            subject_unsupported = False
            if decision.subject_declared:
                supported = collect_attribution_subjects(
                    event_ids=(*support_ids_merged, *contradict_ids_merged),
                    events_by_id=events_by_id,
                    memory_ids=related_ids_merged,
                    memories_by_id=memories_by_id,
                )
                resolved, status = resolve_subject(decision.subject, supported)
                if decision.subject is None:
                    current_subject = None
                elif status in ("supported", "inferred"):
                    current_subject = resolved
                elif status in ("unsupported", "conflict"):
                    # Do not adopt a subject the evidence does not support.
                    subject_unsupported = True
            profile = build_evidence_profile(
                snapshot,
                supporting_evidence_ids=support_ids_merged,
                contradicting_evidence_ids=contradict_ids_merged,
                related_memory_ids=related_ids_merged,
                prediction_validated=decision.prediction_validated,
                initial_supporting_evidence_ids=hypothesis.supporting_evidence_ids,
            )
            current_confidence = compute_confidence(
                current_confidence,
                decision=decision.decision,
                model_confidence=decision.confidence,
                profile=profile,
                previous_profile=previous_profile,
            )
            if subject_unsupported:
                current_confidence = min(
                    current_confidence, UNKNOWN_ATTRIBUTION_CONFIDENCE_CAP
                )
            record = VerificationRound(
                hypothesis_id=hypothesis.id,
                round_index=round_index,
                decision=decision.decision,
                statement=current_statement,
                confidence=current_confidence,
                supporting_evidence_ids=support_ids_merged,
                contradicting_evidence_ids=contradict_ids_merged,
                related_memory_ids=related_ids_merged,
                retrieved_memory_ids=tuple(
                    str(item.get("id")) for item in retrieved_memories if item.get("id")
                ),
                retrieved_event_ids=tuple(
                    str(item.get("id")) for item in retrieved_events if item.get("id")
                ),
                question=decision.question,
                rationale=decision.rationale,
                continue_reflection=decision.continue_reflection,
                evidence_profile=profile,
                id=uuid.uuid4().hex,
                created_at=now() if now is not None else None,
                subject=current_subject,
            )
            rounds.append(record)
            hypothesis_rounds.append(record)

            support_ids = list(support_ids_merged)
            contradict_ids = list(contradict_ids_merged)
            related_ids = list(related_ids_merged)
            previous_profile = profile
            last_decision = decision.decision
            last_question = decision.question
            search_query = decision.search_query or ""
            counter_query = decision.counter_query or ""
            round_index += 1

            if decision.decision in {"abandon", "open_question"}:
                break
            if round_index < budget.min_rounds:
                continue
            if not decision.continue_reflection:
                break

        final_status, open_question_text = _resolve_final_state(
            last_decision=last_decision,
            last_question=last_question,
            current_statement=current_statement,
            confidence=current_confidence,
            stopped_by_budget=stopped_by_budget,
        )
        if final_status == "open_question":
            current_confidence = min(current_confidence, OPEN_QUESTION_CONFIDENCE_CAP)
        final_hypothesis = replace(
            hypothesis,
            statement=current_statement,
            confidence=current_confidence,
            subject=current_subject,
            supporting_evidence_ids=tuple(support_ids),
            contradicting_evidence_ids=tuple(contradict_ids),
            related_memory_ids=tuple(related_ids),
            status=final_status,
        )
        updated_hypotheses.append(final_hypothesis)
        if open_question_text is not None:
            evidence_ids = tuple(
                item for item in (*support_ids, *contradict_ids) if item not in ()
            )
            open_questions.append(
                OpenQuestion(
                    question=open_question_text,
                    related_memory_ids=tuple(related_ids),
                    related_evidence_ids=tuple(dict.fromkeys(evidence_ids)),
                    current_hypothesis=current_statement,
                    topic=hypothesis.topic,
                    id=uuid.uuid4().hex,
                    created_at=now() if now is not None else None,
                )
            )

    return VerificationOutcome(
        rounds=tuple(rounds),
        hypotheses=tuple(updated_hypotheses),
        open_questions=tuple(open_questions),
        budget_exhausted=budget_exhausted,
        stopped_reason=stopped_reason,
    )


def ensure_hypothesis_ids(hypotheses: Iterable[Hypothesis]) -> tuple[Hypothesis, ...]:
    """Assign stable ids before verification so rounds can reference them."""
    return tuple(
        hypothesis if hypothesis.id else replace(hypothesis, id=uuid.uuid4().hex)
        for hypothesis in hypotheses
    )
