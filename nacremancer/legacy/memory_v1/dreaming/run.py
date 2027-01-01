"""Manual Dreaming run: frozen snapshot -> conservative extraction -> commit."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import asdict, replace
from datetime import datetime, timezone

from ollama import chat as ollama_chat

from brain..dreaming.consolidation import (
    DreamingProposalError,
    build_consolidation_prompt,
    parse_consolidation_result,
    parse_core_memory_proposals,
)
from brain..dreaming.exploration import (
    build_exploration_prompt,
    filter_repeated_invalid_hypotheses,
    parse_exploration_proposal,
)
from brain..dreaming.forgetting import ForgettingPolicy, ForgettingReport
from brain..dreaming.models import (
    DreamingResult,
    ExplorationProposal,
    KnowledgeCandidate,
    MemoryChangeProposal,
    RelationshipUpdateProposal,
)
from brain..dreaming.relationship_proposal import (
    build_relationship_proposal_prompt,
    parse_relationship_update_proposals,
)
from brain..dreaming.selection import (
    DEFAULT_MEMORY_SELECTION_LIMIT,
    DEFAULT_MEMORY_SELECTION_MAX_TOKENS,
)
from brain..dreaming.store import DreamingStore
from brain..dreaming.verification import (
    DEFAULT_VERIFICATION_MAX_TOKENS,
    ReflectionBudget,
    ensure_hypothesis_ids,
    verify_hypotheses,
)
from config.models import LLM

logger = logging.getLogger(__name__)


class DreamingError(RuntimeError):
    """Raised when a Dreaming run cannot complete."""


#: Temporarily frozen initial value (prototype §6): exploration is more
#: divergent than conservative consolidation, and 0.7 is the accepted default.
DEFAULT_EXPLORATION_TEMPERATURE = 0.7


class Dreaming:
    """Runs one Dreaming cycle against a Memory database.

    A run snapshots pending experience events and existing long-term memories,
    asks the model for conservative Knowledge, then commits memories, evidence,
    version history, processed state and the checkpoint in one transaction.
    Retrying the same ``run_id`` is idempotent and reuses the frozen snapshot.
    """

    def __init__(
        self,
        memory,
        *,
        chat_fn: Callable[..., object] = ollama_chat,
        model: str = LLM,
        temperature: float = 0.1,
        max_tokens: int = 600,
        exploration_model: str | None = None,
        exploration_temperature: float = DEFAULT_EXPLORATION_TEMPERATURE,
        exploration_max_tokens: int = 800,
        verification_model: str | None = None,
        verification_temperature: float = 0.1,
        verification_max_tokens: int = DEFAULT_VERIFICATION_MAX_TOKENS,
        reflection_budget: ReflectionBudget | None = None,
        forgetting_policy: ForgettingPolicy | None = None,
        memory_selection_limit: int = DEFAULT_MEMORY_SELECTION_LIMIT,
        memory_selection_max_tokens: int = DEFAULT_MEMORY_SELECTION_MAX_TOKENS,
        clock=datetime.now,
        store: DreamingStore | None = None,
    ) -> None:
        path = getattr(memory, "path", memory)
        self._owns_store = store is None
        self._store = store or DreamingStore(path, clock=clock)
        self._chat = chat_fn
        self._model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._exploration_model = exploration_model or model
        self._exploration_temperature = exploration_temperature
        self._exploration_max_tokens = exploration_max_tokens
        self._verification_model = verification_model or model
        self._verification_temperature = verification_temperature
        self._verification_max_tokens = verification_max_tokens
        self._reflection_budget = reflection_budget
        self._forgetting_policy = forgetting_policy or ForgettingPolicy()
        self._memory_selection_limit = int(memory_selection_limit)
        self._memory_selection_max_tokens = int(memory_selection_max_tokens)
        self._clock = clock

    def _now(self) -> str:
        return self._clock().astimezone(timezone.utc).isoformat()

    def get_run(self, run_id: str) -> dict | None:
        """Return the stored run record (with parsed snapshot/config)."""
        return self._store.get_run(run_id)

    def run_once(
        self,
        *,
        run_id: str | None = None,
        relationship_context: list[dict] | None = None,
    ) -> DreamingResult:
        """Execute one run, or return the stored result if already completed."""
        run_id = run_id or uuid.uuid4().hex
        existing = self._store.get_run(run_id)
        if existing is not None and existing.get("status") == "completed":
            return self._store.result_for_run(existing)

        if existing is not None:
            snapshot = existing.get("snapshot")
            if not isinstance(snapshot, dict):
                raise DreamingError(f"run {run_id} has no frozen snapshot")
            input_checkpoint = int(existing.get("input_checkpoint") or 0)
            self._store.begin_retry(run_id, now=self._now())
        else:
            input_checkpoint = self._store.latest_checkpoint()
            events = self._store.pending_events(since_checkpoint=input_checkpoint)
            event_dicts = [event.as_dict() for event in events]
            memories = self._store.selected_memory_snapshot(
                event_dicts,
                now=self._now(),
                limit=self._memory_selection_limit,
                max_tokens=self._memory_selection_max_tokens,
            )
            snapshot = {
                "events": event_dicts,
                "memories": memories,
                "relationship_context": [
                    dict(item) for item in (relationship_context or [])
                ],
                "prior_open_questions": [
                    asdict(item)
                    for item in self._store.list_open_questions(status="open")
                ],
                "prior_hypotheses": [
                    asdict(item) for item in self._store.list_hypotheses()
                ],
            }
            self._store.create_run(
                run_id,
                started_at=self._now(),
                input_checkpoint=input_checkpoint,
                snapshot=snapshot,
                model_config={
                    "model": self._model,
                    "temperature": self._temperature,
                    "max_tokens": self._max_tokens,
                    "exploration_model": self._exploration_model,
                    "exploration_temperature": self._exploration_temperature,
                    "exploration_max_tokens": self._exploration_max_tokens,
                    "verification_model": self._verification_model,
                    "verification_temperature": self._verification_temperature,
                    "verification_max_tokens": self._verification_max_tokens,
                    "reflection_budget": (
                        self._reflection_budget.as_dict()
                        if self._reflection_budget is not None
                        else ReflectionBudget().as_dict()
                    ),
                    "forgetting_policy": self._forgetting_policy.as_dict(),
                    "memory_selection": {
                        "limit": self._memory_selection_limit,
                        "max_tokens": self._memory_selection_max_tokens,
                    },
                },
            )

        try:
            events = snapshot.get("events", [])
            valid_memory_ids = [
                memory["id"]
                for memory in snapshot.get("memories", [])
                if memory.get("id")
            ]
            valid_event_ids = [event["id"] for event in events]
            core_proposals = []
            if events:
                self._store.record_run_stage(run_id, "consolidation", now=self._now())
                raw = self._ask_model(snapshot)
                candidates, memory_changes = parse_consolidation_result(
                    raw,
                    valid_event_ids=valid_event_ids,
                    valid_memory_ids=valid_memory_ids,
                    events=events,
                    memories=snapshot.get("memories", []),
                )
                core_proposals = parse_core_memory_proposals(
                    raw,
                    valid_memory_ids=valid_memory_ids,
                    valid_event_ids=valid_event_ids,
                )
                self._store.record_run_stage(run_id, "exploration", now=self._now())
                exploration = parse_exploration_proposal(
                    self._ask_exploration_model(snapshot),
                    valid_memory_ids=valid_memory_ids,
                    valid_event_ids=valid_event_ids,
                    events=events,
                    memories=snapshot.get("memories", []),
                )
                exploration = filter_repeated_invalid_hypotheses(
                    exploration, snapshot.get("prior_hypotheses") or []
                )
                if exploration.hypotheses:
                    self._store.record_run_stage(
                        run_id, "verification", now=self._now()
                    )
                    exploration = replace(
                        exploration,
                        hypotheses=ensure_hypothesis_ids(exploration.hypotheses),
                    )
                    budget = (
                        self._reflection_budget.fresh()
                        if self._reflection_budget is not None
                        else ReflectionBudget()
                    )
                    verification = verify_hypotheses(
                        exploration.hypotheses,
                        snapshot=snapshot,
                        ask=self._ask_verification_model,
                        budget=budget,
                        max_completion_per_call=self._verification_max_tokens,
                        now=self._now,
                    )
                else:
                    verification = None
            else:
                candidates = []
                memory_changes = []
                exploration = ExplorationProposal()
                verification = None
            relationship_proposals: list[RelationshipUpdateProposal] = []
            relationship_context = snapshot.get("relationship_context") or []
            if events and relationship_context:
                self._store.record_run_stage(
                    run_id, "relationship_proposal", now=self._now()
                )
                owners = {
                    str(item.get("target_subject_id")): (
                        str(item.get("owner_id"))
                        if item.get("owner_id") is not None
                        else None
                    )
                    for item in relationship_context
                    if isinstance(item, dict) and item.get("target_subject_id")
                }
                relationship_proposals = [
                    replace(item, owner_id=owners.get(item.target_subject_id))
                    for item in parse_relationship_update_proposals(
                        self._ask_relationship_model(snapshot),
                        valid_event_ids=valid_event_ids,
                        valid_memory_ids=valid_memory_ids,
                        valid_target_ids=list(owners),
                    )
                ]
            output_checkpoint = max(
                (int(event.get("seq", 0)) for event in events),
                default=input_checkpoint,
            )
            self._store.record_run_stage(run_id, "commit", now=self._now())
            memory_ids = self._store.commit_run(
                run_id,
                snapshot=snapshot,
                candidates=candidates,
                input_checkpoint=input_checkpoint,
                output_checkpoint=output_checkpoint,
                completed_at=self._now(),
                exploration=exploration,
                verification=verification,
                memory_changes=memory_changes,
                relationship_proposals=relationship_proposals,
                core_proposals=core_proposals,
                forgetting_policy=self._forgetting_policy,
            )
            forgetting_report = self._store.last_forgetting_report or ForgettingReport()
            return DreamingResult(
                run_id=run_id,
                status="completed",
                memory_ids=tuple(memory_ids),
                input_checkpoint=input_checkpoint,
                output_checkpoint=output_checkpoint,
                association_ids=tuple(
                    item.id for item in self._store.associations_for_run(run_id)
                ),
                hypothesis_ids=tuple(
                    item.id for item in self._store.hypotheses_for_run(run_id)
                ),
                open_question_ids=tuple(
                    item.id for item in self._store.open_questions_for_run(run_id)
                ),
                verification_round_ids=tuple(
                    item.id for item in self._store.verification_rounds_for_run(run_id)
                ),
                memory_change_ids=tuple(
                    item.id for item in self._store.memory_changes_for_run(run_id)
                ),
                staged_change_ids=tuple(
                    item.id
                    for item in self._store.memory_changes_for_run(run_id)
                    if item.status == "pending"
                ),
                relationship_proposal_ids=tuple(
                    item.id
                    for item in self._store.relationship_proposals_for_run(run_id)
                ),
                core_proposal_ids=tuple(
                    item.id for item in self._store.core_proposals_for_run(run_id)
                ),
                dormant_memory_ids=forgetting_report.dormant_ids,
                reactivated_memory_ids=forgetting_report.reactivated_ids,
                archived_evidence_ids=forgetting_report.archived_evidence_ids,
                reactivated_question_ids=tuple(
                    item.id
                    for item in self._store.reactivated_open_questions_for_run(run_id)
                ),
            )
        except Exception as exc:
            try:
                self._store.mark_run_failed(
                    run_id, error=f"{type(exc).__name__}: {exc}"
                )
            except Exception:  # status update is best-effort; keep original error
                logger.debug("dreaming run status update failed", exc_info=True)
            raise

    def _call_model(
        self,
        prompt: str,
        *,
        model: str,
        temperature: float,
        max_tokens: int,
        phase: str,
    ) -> str:
        try:
            response = self._chat(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                format="json",
                options={
                    "temperature": temperature,
                    "num_predict": max_tokens,
                },
            )
        except Exception as exc:
            raise DreamingError(f"{phase} model call failed: {exc}") from exc
        content = getattr(getattr(response, "message", None), "content", None)
        if content is None and isinstance(response, dict):
            message = response.get("message")
            if isinstance(message, dict):
                content = message.get("content")
        if not isinstance(content, str):
            raise DreamingProposalError("model response has no content string")
        return content

    def _ask_model(self, snapshot: dict) -> str:
        return self._call_model(
            build_consolidation_prompt(snapshot),
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            phase="consolidation",
        )

    def _ask_exploration_model(self, snapshot: dict) -> str:
        return self._call_model(
            build_exploration_prompt(snapshot),
            model=self._exploration_model,
            temperature=self._exploration_temperature,
            max_tokens=self._exploration_max_tokens,
            phase="exploration",
        )

    def _ask_relationship_model(self, snapshot: dict) -> str:
        return self._call_model(
            build_relationship_proposal_prompt(
                snapshot, snapshot.get("relationship_context") or []
            ),
            model=self._model,
            temperature=self._temperature,
            max_tokens=self._max_tokens,
            phase="relationship_proposal",
        )

    def _ask_verification_model(self, prompt: str) -> str:
        return self._call_model(
            prompt,
            model=self._verification_model,
            temperature=self._verification_temperature,
            max_tokens=self._verification_max_tokens,
            phase="verification",
        )

    def recover_run(self, run_id: str) -> DreamingResult:
        """Resume/retry one incomplete run from its frozen snapshot."""
        return self.run_once(run_id=run_id)

    def recoverable_runs(self) -> list[dict]:
        """Incomplete runs left by a crash or failure."""
        return self._store.recoverable_runs()

    def recover_incomplete_runs(self) -> list[DreamingResult]:
        """Retry all incomplete runs in order; failures stay persisted."""
        results: list[DreamingResult] = []
        for run in self._store.recoverable_runs():
            results.append(self.recover_run(str(run["id"])))
        return results

    def close(self) -> None:
        if self._owns_store:
            self._store.close()

    def __enter__(self) -> "Dreaming":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
