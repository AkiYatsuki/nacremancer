"""Dream loop over the memory graph.

The Dreamer is not a chat tool: its actions only exist inside ``dream()``.
It searches historical nodes, inspects them, and uses the three graph write
operations to form or revise associations. The LLM sees a message history made
of real assistant Action messages and user ActionResult messages.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

from nacremancer.persona import current_persona

from .models import DreamState, Node
from .operations import attach_sources, create_association, revise_association
from nacremancer.person_profile import PersonProfileStore
from .recall import recall
from .store import SQLite
from .topics import list_topics, topic_candidates_block

logger = logging.getLogger(__name__)

DEFAULT_MAX_STEPS = 10
DEFAULT_MAX_MODEL_CALLS = 12
DEFAULT_MAX_NEW_NODES = 8
DEFAULT_MAX_NEW_EDGES = 24
DEFAULT_MAX_SEARCH_RESULTS = 10
DEFAULT_NO_PROGRESS_LIMIT = 2
DEFAULT_SESSION_BATCH_SIZE = 4
CONTINUITY_TOPICS = ("session_scene", "session_summary")

_ACTIONS = {
    "search_nodes",
    "inspect_node",
    "create_association",
    "attach_sources",
    "revise_association",
    "create_person",
    "update_person",
    "finish",
}


@dataclass(frozen=True)
class DreamAction:
    """One validated-by-shape action requested by the model."""

    action: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw: str | None = None

    @classmethod
    def from_decision(cls, decision: Any) -> "DreamAction":
        if isinstance(decision, cls):
            return decision
        if isinstance(decision, dict):
            data = dict(decision)
            raw = None
        else:
            data = {
                "action": getattr(decision, "action", None),
                "arguments": getattr(decision, "arguments", None),
            }
            raw = None
        action = data.pop("action", None)
        if not isinstance(action, str) or not action:
            raise ValueError("dream action must be a non-empty string")
        arguments = data.pop("arguments", None)
        if isinstance(arguments, dict):
            data = {**arguments, **data}
        elif arguments is not None:
            raise ValueError("dream action arguments must be an object")
        return cls(action=action, arguments=data, raw=raw)

    def as_dict(self) -> dict[str, Any]:
        return {"action": self.action, "arguments": self.arguments}


@dataclass(frozen=True)
class ActionResult:
    """Execution result sent back to the model as a user message."""

    action: str
    status: str
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": "action_result",
            "action": self.action,
            "status": self.status,
            "result": self.result,
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload

    @property
    def changed(self) -> bool:
        return self.status == "success" and bool(self.result.get("changed"))

    @property
    def progress(self) -> bool:
        if self.status != "success":
            return False
        return bool(self.result.get("progress", self.result.get("changed")))


@dataclass
class DreamContext:
    """Message context for one dream run.

    ``messages`` is directly usable as an Ollama/OpenAI chat message list:
    system prompt -> seed user message -> alternating assistant Action and
    user ActionResult JSON messages.
    """

    seed_ids: list[str]
    messages: list[dict[str, str]]
    actions: list[DreamAction] = field(default_factory=list)
    history: list[ActionResult] = field(default_factory=list)

    def append_action(self, action: DreamAction) -> None:
        self.actions.append(action)
        if action.action == "invalid" and action.raw is not None:
            content = action.raw
        else:
            content = json.dumps(action.as_dict(), ensure_ascii=False)
        self.messages.append({"role": "assistant", "content": content})

    def append_result(self, result: ActionResult) -> None:
        self.history.append(result)
        self.messages.append(
            {
                "role": "user",
                "content": json.dumps(result.as_dict(), ensure_ascii=False),
            }
        )


class DreamModel(Protocol):
    def decide(self, *, context: DreamContext, budget: int) -> Any:
        """Return a DreamAction (or action dict) for the next step."""


def build_dream_system_prompt(persona: str | None = None) -> str:
    """Shared persona core + dream contract (loaded from the persona module)."""
    configured = current_persona()
    core = configured.core if persona is None else persona.strip()
    dream_mode = configured.dream_mode
    parts = [part for part in (core, dream_mode) if part]
    return "\n\n".join(parts) + ("\n" if parts else "")


def _render_seed(store: SQLite, seed_id: str) -> str:
    info = inspect_node(store, seed_id)
    if info is None:
        return json.dumps({"seed_id": seed_id, "status": "not_found"})
    return json.dumps(
        {
            "seed_id": seed_id,
            "node": info["node"],
            "sources": info["sources"],
            "relations": info["relations"],
        },
        ensure_ascii=False,
    )


def build_dream_messages(
    store: SQLite,
    seed_ids: Iterable[str],
    *,
    persona: str | None = None,
) -> list[dict[str, str]]:
    """Build the initial system + user messages for a dream run."""
    seeds = list(seed_ids)
    seed_block = "\n".join(_render_seed(store, seed_id) for seed_id in seeds)
    topic_block = topic_candidates_block(
        [topic.display for topic in list_topics(store)]
    )
    user_content = (
        "[Dream seed: nodes to begin with]\n"
        f"{seed_block or '(no seeds)'}\n\n"
        + topic_block
        + "These seed nodes are the starting point, not the only material you "
        "may inspect. Search or inspect related memories when that helps "
        "judge the evidence. Return your first JSON action now."
    )
    return [
        {"role": "system", "content": build_dream_system_prompt(persona)},
        {"role": "user", "content": user_content},
    ]


def _parse_timestamp(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def fact_seed_ids(
    db: Path | str,
    *,
    since: datetime | None = None,
    limit: int | None = None,
) -> list[str]:
    """Fact ids ordered newest-first, excluding transient continuity topics."""
    if since is not None and since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    store = SQLite(db, read_only=True)
    try:
        nodes = store.recent(limit=limit or 10_000, types=("fact",))
    except sqlite3.OperationalError:
        return []  # database not migrated to v2 yet
    finally:
        store.close()
    ids: list[str] = []
    for node in nodes:
        if node.topic is not None and node.topic.name in CONTINUITY_TOPICS:
            continue
        if since is not None:
            created = _parse_timestamp(node.created_at)
            if created is not None and created < since:
                continue
        ids.append(node.id)
    return ids[:limit] if limit is not None else ids


def seed_batches(ids: list[str], size: int) -> list[list[str]]:
    size = max(1, size)
    return [ids[index : index + size] for index in range(0, len(ids), size)]


def _extract_json_object(raw: str) -> Any:
    text = (raw or "").strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start : end + 1])
        raise


def parse_dream_action(raw: str) -> DreamAction:
    """Parse one model reply into a DreamAction."""
    payload = _extract_json_object(raw)
    if not isinstance(payload, dict):
        raise ValueError("dream action must be a JSON object")
    try:
        action = DreamAction.from_decision(payload)
    except ValueError as exc:
        raise ValueError(f"invalid dream action: {exc}") from exc
    return DreamAction(action=action.action, arguments=action.arguments, raw=raw)


class ChatDreamModel:
    """Adapter from a chat-completion callable to DreamAction."""

    def __init__(
        self,
        *,
        chat_fn: Callable[..., Any] | None = None,
        model: str = "",
        temperature: float = 0.2,
        options: dict[str, Any] | None = None,
    ) -> None:
        if chat_fn is None:
            from ollama import chat as chat_fn
        self._chat = chat_fn
        self.model = model
        self.temperature = temperature
        self.options = dict(options or {})
        self.options.setdefault("temperature", temperature)

    def decide(self, *, context: DreamContext, budget: int) -> DreamAction:
        # Keep strict user/assistant alternation for Ollama chat templates:
        # attach the budget note to the last user message instead of adding a
        # second consecutive user message.
        messages = [dict(message) for message in context.messages]
        budget_note = (
            f"[Dream budget] {budget} action(s) remaining. "
            "Reply with exactly one JSON object: "
            '{"action": "...", "arguments": {...}}'
        )
        if messages and messages[-1].get("role") == "user":
            previous = str(messages[-1].get("content") or "")
            messages[-1]["content"] = (
                f"{previous}\n\n{budget_note}" if previous else budget_note
            )
        else:
            messages.append({"role": "user", "content": budget_note})
        response = self._chat(model=self.model, messages=messages, options=self.options)
        message = getattr(response, "message", None)
        content = getattr(message, "content", None)
        if content is None and isinstance(response, dict):
            content = response.get("message", {}).get("content")
        if not isinstance(content, str):
            return DreamAction(
                action="invalid",
                arguments={"error": "model response has no content"},
                raw=repr(content),
            )
        try:
            return parse_dream_action(content)
        except (ValueError, json.JSONDecodeError) as exc:
            return DreamAction(
                action="invalid",
                arguments={"error": str(exc)},
                raw=content,
            )


def search_nodes(
    store: SQLite,
    query: str,
    *,
    types: Iterable[str] | None = None,
    limit: int = 5,
    cursor: str | int | None = None,
) -> list[Node]:
    capped = max(1, min(int(limit), DEFAULT_MAX_SEARCH_RESULTS))
    return recall(
        store,
        query,
        limit=capped,
        types=tuple(types) if types else ("fact", "association"),
        cursor=cursor,
    )


def inspect_node(store: SQLite, node_id: str) -> dict[str, Any] | None:
    node = store.get_node(node_id)
    if node is None:
        return None
    sources = [
        {**source.as_dict(), "relation": edge.kind}
        for edge in store.list_edges(target_id=node_id)
        if (source := store.get_node(edge.source_id)) is not None
    ]
    relations = [
        {**target.as_dict(), "relation": edge.kind}
        for edge in store.list_edges(source_id=node_id)
        if (target := store.get_node(edge.target_id)) is not None
    ]
    return {
        "node": node.as_dict(),
        "sources": sources,
        "relations": relations,
    }


def _error(action: str, error: str) -> ActionResult:
    return ActionResult(action=action, status="error", error=error)


def execute_action(
    store: SQLite,
    decision: Any,
    state: DreamState | None = None,
    persons_dir: Path | str | None = None,
) -> ActionResult:
    """Execute one dream decision and return a structured result."""
    try:
        action = DreamAction.from_decision(decision)
    except ValueError as exc:
        return _error("invalid", str(exc))

    if action.action not in _ACTIONS:
        return _error(
            action.action,
            f"unknown dream action: {action.action!r}; allowed: {sorted(_ACTIONS)}",
        )

    arguments = action.arguments
    try:
        if action.action == "finish":
            reason = str(arguments.get("reason") or "finished")
            if state is not None:
                state.stop(reason)
            return ActionResult(
                action="finish",
                status="success",
                result={"reason": reason, "changed": False},
            )

        if action.action == "search_nodes":
            before = set(state.discovered_nodes) if state is not None else set()
            nodes = search_nodes(
                store,
                str(arguments.get("query", "")),
                types=arguments.get("types"),
                limit=int(arguments.get("limit", 5)),
                cursor=arguments.get("cursor"),
            )
            if state is not None:
                state.discovered_nodes.update(node.id for node in nodes)
                progress = any(node.id not in before for node in nodes)
            else:
                progress = bool(nodes)
            return ActionResult(
                action="search_nodes",
                status="success",
                result={
                    "nodes": [node.as_dict() for node in nodes],
                    "changed": False,
                    "progress": progress,
                },
            )

        if action.action == "inspect_node":
            node_id = str(arguments["node_id"])
            inspected = inspect_node(store, node_id)
            if inspected is None:
                return _error(action.action, f"node not found: {node_id}")
            if state is not None:
                progress = node_id not in state.inspected_nodes
                state.discovered_nodes.add(node_id)
                state.inspected_nodes.add(node_id)
            else:
                progress = True
            return ActionResult(
                action="inspect_node",
                status="success",
                result={
                    "node": inspected["node"],
                    "sources": inspected["sources"],
                    "relations": inspected["relations"],
                    "changed": False,
                    "progress": progress,
                },
            )

        if action.action == "create_person":
            person_id = str(arguments.get("person_id") or arguments.get("id") or "")
            profile_store = PersonProfileStore(
                persons_dir or current_persona().persons_dir
            )
            profile, created = profile_store.create(
                person_id,
                subject_kind=str(arguments.get("subject_kind") or "human"),
                owner_id=current_persona().subject_id,
            )
            return ActionResult(
                action="create_person",
                status="success",
                result={
                    "person_id": profile.person_id,
                    "created": created,
                    "changed": created,
                    "progress": created,
                },
            )

        if action.action == "update_person":
            person_id = str(arguments.get("person_id") or arguments.get("id") or "")
            section = str(arguments.get("section") or "Understanding")
            content = str(arguments.get("content") or "")
            profile_store = PersonProfileStore(
                persons_dir or current_persona().persons_dir
            )
            existing = profile_store.load(person_id)
            if existing is None:
                return _error(
                    action.action,
                    f"person profile not found: {person_id}; use create_person first",
                )
            before_revision = existing.revision
            updated = profile_store.update_section(person_id, section, content)
            changed = updated.revision > before_revision
            return ActionResult(
                action="update_person",
                status="success",
                result={
                    "person_id": person_id,
                    "revision": updated.revision,
                    "changed": changed,
                    "progress": changed,
                },
            )

        if action.action == "create_association":
            source_ids = list(arguments.get("source_ids") or ())
            topic = arguments.get("topic")
            node_id = create_association(
                store,
                content=str(arguments["content"]),
                source_ids=source_ids,
                confidence=float(arguments["confidence"]),
                topic=str(topic) if topic is not None else None,
            )
            if state is not None:
                state.created_nodes.append(node_id)
                state.created_edges += len(dict.fromkeys(source_ids))
                state.discovered_nodes.add(node_id)
            return ActionResult(
                action="create_association",
                status="success",
                result={
                    "node_id": node_id,
                    "created_edge_count": len(dict.fromkeys(source_ids)),
                    "changed": True,
                    "progress": True,
                },
            )

        if action.action == "attach_sources":
            association_id = str(arguments["association_id"])
            relation = str(arguments.get("relation") or "supports")
            added = attach_sources(
                store,
                association_id=association_id,
                source_ids=list(arguments.get("source_ids") or ()),
                relation=relation,
            )
            if state is not None:
                state.created_edges += added
            return ActionResult(
                action="attach_sources",
                status="success",
                result={
                    "association_id": association_id,
                    "relation": relation,
                    "added_edges": added,
                    "changed": added > 0,
                    "progress": added > 0,
                },
            )

        content_value = arguments.get("content")
        confidence_value = arguments.get("confidence")
        updated = revise_association(
            store,
            association_id=str(arguments["association_id"]),
            content=str(content_value) if content_value is not None else None,
            confidence=(
                float(confidence_value) if confidence_value is not None else None
            ),
        )
        if state is not None:
            state.revised_nodes.append(updated.id)
        return ActionResult(
            action="revise_association",
            status="success",
            result={
                "node": updated.as_dict(),
                "changed": True,
                "progress": True,
            },
        )
    except (KeyError, TypeError, ValueError) as exc:
        return _error(action.action, str(exc))
    except Exception as exc:  # keep failed writes out of the loop's control flow
        return _error(action.action, f"{type(exc).__name__}: {exc}")


def evaluate_stop(
    state: DreamState,
    *,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_model_calls: int = DEFAULT_MAX_MODEL_CALLS,
    max_new_nodes: int = DEFAULT_MAX_NEW_NODES,
    max_new_edges: int = DEFAULT_MAX_NEW_EDGES,
    no_progress_limit: int = DEFAULT_NO_PROGRESS_LIMIT,
) -> bool:
    """Hard stop conditions in addition to an explicit ``finish`` action."""
    if state.stop_reason is not None:
        return True
    if state.step_count >= max_steps:
        state.stop("max_steps")
        return True
    if state.model_calls >= max_model_calls:
        state.stop("max_model_calls")
        return True
    if len(state.created_nodes) >= max_new_nodes:
        state.stop("max_new_nodes")
        return True
    if state.created_edges >= max_new_edges:
        state.stop("max_new_edges")
        return True
    if state.no_progress_count >= no_progress_limit:
        state.stop("no_progress")
        return True
    return False


class Dreamer:
    """Runs a bounded dream loop against the memory store."""

    def __init__(
        self,
        store: SQLite,
        model: DreamModel,
        *,
        max_steps: int = DEFAULT_MAX_STEPS,
        max_model_calls: int = DEFAULT_MAX_MODEL_CALLS,
        max_new_nodes: int = DEFAULT_MAX_NEW_NODES,
        max_new_edges: int = DEFAULT_MAX_NEW_EDGES,
        no_progress_limit: int = DEFAULT_NO_PROGRESS_LIMIT,
        persona: str | None = None,
        persons_dir: Path | str | None = None,
    ) -> None:
        self.store = store
        self.model = model
        self.max_steps = max_steps
        self.max_model_calls = max_model_calls
        self.max_new_nodes = max_new_nodes
        self.max_new_edges = max_new_edges
        self.no_progress_limit = no_progress_limit
        self.persona = persona
        self.persons_dir = persons_dir
        self.last_context: DreamContext | None = None

    def search_nodes(self, query: str, **kwargs: Any) -> list[Node]:
        return search_nodes(self.store, query, **kwargs)

    def inspect_node(self, node_id: str) -> dict[str, Any] | None:
        return inspect_node(self.store, node_id)

    def execute_action(
        self, decision: Any, state: DreamState | None = None
    ) -> ActionResult:
        return execute_action(
            self.store, decision, state, persons_dir=self.persons_dir
        )

    def evaluate_stop(self, state: DreamState) -> bool:
        return evaluate_stop(
            state,
            max_steps=self.max_steps,
            max_model_calls=self.max_model_calls,
            max_new_nodes=self.max_new_nodes,
            max_new_edges=self.max_new_edges,
            no_progress_limit=self.no_progress_limit,
        )

    def dream(self, seed_ids: Iterable[str] = ()) -> dict[str, Any]:
        started = time.perf_counter()
        seed_list = list(seed_ids)
        logger.info(
            "dream | start | at=%s seeds=%d max_steps=%d max_nodes=%d max_edges=%d",
            datetime.now().isoformat(timespec="milliseconds"),
            len(seed_list),
            self.max_steps,
            self.max_new_nodes,
            self.max_new_edges,
        )
        logger.debug("dream | seeds | ids=%s", seed_list)
        state = DreamState(seed_ids=seed_list, discovered_nodes=set(seed_list))
        context = DreamContext(
            seed_ids=list(state.seed_ids),
            messages=build_dream_messages(
                self.store, state.seed_ids, persona=self.persona
            ),
        )
        self.last_context = context
        seen_actions: set[tuple[str, str]] = set()
        while not self.evaluate_stop(state):
            step_number = state.step_count + 1
            step_started = time.perf_counter()
            budget = max(0, self.max_steps - state.step_count)
            logger.debug(
                "dream | step %d | decide | budget=%d since_start=%.3fs",
                step_number,
                budget,
                step_started - started,
            )
            try:
                decision = self.model.decide(context=context, budget=budget)
                action = DreamAction.from_decision(decision)
            except Exception as exc:
                state.model_calls += 1
                state.step_count += 1
                error_text = f"model error: {exc}"
                logger.warning(
                    "dream | step %d | model_error | %s decide=%.3fs since_start=%.3fs",
                    step_number,
                    error_text,
                    time.perf_counter() - step_started,
                    time.perf_counter() - started,
                )
                # Keep assistant/user alternation for strict chat templates.
                context.append_action(
                    DreamAction(
                        action="invalid",
                        arguments={"error": error_text},
                        raw=json.dumps(
                            {"action": "invalid", "error": error_text},
                            ensure_ascii=False,
                        ),
                    )
                )
                result = _error("invalid", error_text)
                context.append_result(result)
                state.no_progress_count += 1
                continue

            state.model_calls += 1
            state.step_count += 1
            decided_at = time.perf_counter()
            logger.debug(
                "dream | step %d | action | action=%s arguments=%s "
                "decide=%.3fs since_start=%.3fs",
                step_number,
                action.action,
                json.dumps(action.arguments, ensure_ascii=False, sort_keys=True),
                decided_at - step_started,
                decided_at - started,
            )
            context.append_action(action)

            if action.action == "finish":
                reason = str(action.arguments.get("reason") or "finished")
                state.stop(reason)
                logger.info(
                    "dream | finish | reason=%r since_start=%.3fs",
                    reason,
                    time.perf_counter() - started,
                )
                context.append_result(
                    ActionResult(
                        action="finish",
                        status="success",
                        result={"reason": reason, "changed": False},
                    )
                )
                break

            action_key = (
                action.action,
                json.dumps(action.arguments, sort_keys=True, ensure_ascii=False),
            )
            if action_key in seen_actions:
                logger.debug(
                    "dream | step %d | duplicate | action=%s",
                    step_number,
                    action.action,
                )
                result = _error(
                    action.action,
                    "duplicate action: identical arguments were already tried; "
                    "inspect an unseen node, create a grounded association, or finish",
                )
            else:
                seen_actions.add(action_key)
                execute_started = time.perf_counter()
                result = self.execute_action(action, state)
                executed_at = time.perf_counter()
                logger.debug(
                    "dream | step %d | execute | action=%s status=%s "
                    "changed=%s progress=%s error=%r result=%s "
                    "exec=%.3fs since_start=%.3fs",
                    step_number,
                    action.action,
                    result.status,
                    result.changed,
                    result.progress,
                    result.error,
                    json.dumps(result.result, ensure_ascii=False, default=str)[:500],
                    executed_at - execute_started,
                    executed_at - started,
                )
            context.append_result(result)
            if result.progress:
                state.no_progress_count = 0
            else:
                state.no_progress_count += 1

        elapsed = time.perf_counter() - started
        logger.info(
            "dream | done | stop=%s steps=%d calls=%d created=%d edges=%d "
            "revised=%d elapsed=%.3fs",
            state.stop_reason,
            state.step_count,
            state.model_calls,
            len(state.created_nodes),
            state.created_edges,
            len(state.revised_nodes),
            elapsed,
        )
        logger.debug(
            "dream | done | created_ids=%s revised_ids=%s discovered=%d inspected=%d",
            list(state.created_nodes),
            list(state.revised_nodes),
            len(state.discovered_nodes),
            len(state.inspected_nodes),
        )
        return {
            "created_associations": list(state.created_nodes),
            "attached_edges": state.created_edges,
            "revised_associations": list(state.revised_nodes),
            "discovered_nodes": sorted(state.discovered_nodes),
            "inspected_nodes": sorted(state.inspected_nodes),
            "stop_reason": state.stop_reason,
            "steps": state.step_count,
            "model_calls": state.model_calls,
            "budget_used": {
                "model_calls": state.model_calls,
                "actions": state.step_count,
            },
        }


def dream(
    store: SQLite,
    seed_ids: Iterable[str] = (),
    *,
    model: DreamModel,
    max_steps: int = DEFAULT_MAX_STEPS,
    max_model_calls: int = DEFAULT_MAX_MODEL_CALLS,
    max_new_nodes: int = DEFAULT_MAX_NEW_NODES,
    max_new_edges: int = DEFAULT_MAX_NEW_EDGES,
    no_progress_limit: int = DEFAULT_NO_PROGRESS_LIMIT,
    persona: str | None = None,
    persons_dir: Path | str | None = None,
) -> dict[str, Any]:
    return Dreamer(
        store,
        model,
        max_steps=max_steps,
        max_model_calls=max_model_calls,
        max_new_nodes=max_new_nodes,
        max_new_edges=max_new_edges,
        no_progress_limit=no_progress_limit,
        persona=persona,
        persons_dir=persons_dir,
    ).dream(seed_ids)


def dream_facts(
    db: Path | str,
    *,
    model: DreamModel,
    since: datetime | None = None,
    batch: int = DEFAULT_SESSION_BATCH_SIZE,
    max_steps: int = DEFAULT_MAX_STEPS,
    limit: int | None = None,
    persons_dir: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Run bounded dream batches over facts written since ``since``.

    One model instance is reused across batches; the store is opened and
    closed here. An empty seed set is a no-op that returns ``[]``. Model or
    store errors propagate so the caller decides whether to swallow them
    (the runtime treats session-end dreaming as best-effort).
    """
    started = time.perf_counter()
    db_path = Path(db)
    ids = fact_seed_ids(db_path, since=since, limit=limit)
    batches = seed_batches(ids, batch)
    logger.info(
        "dream | session | start | at=%s db=%s model=%s facts=%d batches=%d "
        "batch_size=%d max_steps=%d since=%s",
        datetime.now().isoformat(timespec="milliseconds"),
        db_path,
        getattr(model, "model", "") or type(model).__name__,
        len(ids),
        len(batches),
        max(1, batch),
        max_steps,
        since.isoformat() if since is not None else "all",
    )
    logger.debug("dream | session | seed_ids=%s", ids)
    if not batches:
        logger.info(
            "dream | session | skip | no facts | elapsed=%.3fs",
            time.perf_counter() - started,
        )
        return []

    store = SQLite(db_path)
    reports: list[dict[str, Any]] = []
    try:
        for index, batch_ids in enumerate(batches, 1):
            batch_started = time.perf_counter()
            logger.info(
                "dream | session | batch %d/%d | start | at=%s seeds=%d",
                index,
                len(batches),
                datetime.now().isoformat(timespec="milliseconds"),
                len(batch_ids),
            )
            logger.debug(
                "dream | session | batch %d/%d | seed_ids=%s",
                index,
                len(batches),
                batch_ids,
            )
            report = dream(
                store,
                batch_ids,
                model=model,
                max_steps=max_steps,
                persons_dir=persons_dir,
            )
            reports.append(report)
            logger.info(
                "dream | session | batch %d/%d | done | created=%d edges=%d "
                "revised=%d stop=%s steps=%d calls=%d elapsed=%.3fs",
                index,
                len(batches),
                len(report.get("created_associations") or ()),
                report.get("attached_edges", 0),
                len(report.get("revised_associations") or ()),
                report.get("stop_reason"),
                report.get("steps", 0),
                report.get("model_calls", 0),
                time.perf_counter() - batch_started,
            )
        logger.info(
            "dream | session | complete | at=%s batches=%d created=%d edges=%d "
            "revised=%d elapsed=%.3fs",
            datetime.now().isoformat(timespec="milliseconds"),
            len(reports),
            sum(len(r.get("created_associations") or ()) for r in reports),
            sum(r.get("attached_edges", 0) for r in reports),
            sum(len(r.get("revised_associations") or ()) for r in reports),
            time.perf_counter() - started,
        )
        return reports
    finally:
        store.close()
