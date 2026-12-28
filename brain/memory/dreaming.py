"""Dream loop over the memory graph.

The Dreamer is not a chat tool: its actions only exist inside ``dream()``.
It searches historical nodes, inspects them, and uses the three graph write
operations to form or revise associations. The LLM sees a message history made
of real assistant Action messages and user ActionResult messages.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from .models import DreamState, Node
from .operations import attach_sources, create_association, revise_association
from .recall import recall
from .store import SQLite
from .topics import list_topics, topic_candidates_block

DEFAULT_MAX_STEPS = 10
DEFAULT_MAX_MODEL_CALLS = 12
DEFAULT_MAX_NEW_NODES = 8
DEFAULT_MAX_NEW_EDGES = 24
DEFAULT_MAX_SEARCH_RESULTS = 10
DEFAULT_NO_PROGRESS_LIMIT = 2

_PERSONA_DIR = Path(__file__).resolve().parents[2] / "persona"
_ANI_CORE_PATH = _PERSONA_DIR / "ani-core.md"
_DREAM_MODE_PATH = _PERSONA_DIR / "dream-mode.md"

_ACTIONS = {
    "search_nodes",
    "inspect_node",
    "create_association",
    "attach_sources",
    "revise_association",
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


def _read_persona_file(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _load_ani_core() -> str:
    return _read_persona_file(_ANI_CORE_PATH)


def _load_dream_mode() -> str:
    return _read_persona_file(_DREAM_MODE_PATH)


def build_dream_system_prompt(persona: str | None = None) -> str:
    """Shared Ani Core + Dream Mode contract (loaded from persona files)."""
    core = _load_ani_core() if persona is None else persona.strip()
    dream_mode = _load_dream_mode()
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
    ) -> None:
        self.store = store
        self.model = model
        self.max_steps = max_steps
        self.max_model_calls = max_model_calls
        self.max_new_nodes = max_new_nodes
        self.max_new_edges = max_new_edges
        self.no_progress_limit = no_progress_limit
        self.persona = persona
        self.last_context: DreamContext | None = None

    def search_nodes(self, query: str, **kwargs: Any) -> list[Node]:
        return search_nodes(self.store, query, **kwargs)

    def inspect_node(self, node_id: str) -> dict[str, Any] | None:
        return inspect_node(self.store, node_id)

    def execute_action(
        self, decision: Any, state: DreamState | None = None
    ) -> ActionResult:
        return execute_action(self.store, decision, state)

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
        seed_list = list(seed_ids)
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
            budget = max(0, self.max_steps - state.step_count)
            try:
                decision = self.model.decide(context=context, budget=budget)
                action = DreamAction.from_decision(decision)
            except Exception as exc:
                state.model_calls += 1
                state.step_count += 1
                error_text = f"model error: {exc}"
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
            context.append_action(action)

            if action.action == "finish":
                reason = str(action.arguments.get("reason") or "finished")
                state.stop(reason)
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
                result = _error(
                    action.action,
                    "duplicate action: identical arguments were already tried; "
                    "inspect an unseen node, create a grounded association, or finish",
                )
            else:
                seen_actions.add(action_key)
                result = self.execute_action(action, state)
            context.append_result(result)
            if result.progress:
                state.no_progress_count = 0
            else:
                state.no_progress_count += 1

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
    ).dream(seed_ids)
