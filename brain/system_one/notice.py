import json
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

from ollama import SystemOneNoulAnswer, chat, systemone

from brain.memory import Memory
from config.models import LLM, SYSTEM_ONE_MODEL

logger = logging.getLogger(__name__)

NOTICE_THRESHOLD = 0.9


@dataclass(frozen=True)
class Context:
    scene: str
    dialogue: Mapping[str, str]
    with_whom: str | None = None


class State(Protocol):
    name: str

    def update(self, context: Context) -> None: ...


def _render_dialogue(dialogue: Mapping[str, str]) -> str:
    lines: list[str] = []
    for speaker, text in dialogue.items():
        text = str(text).strip()
        if text:
            lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def build_memory_prompt(context: Context) -> str:
    """Build the persona-free prompt that asks for one memory entry."""
    dialogue = _render_dialogue(context.dialogue) or "(empty)"
    return (
        "You keep Ani's long-term memory. Read the scene and dialogue below.\n"
        "Decide whether there is ONE thing worth remembering later. Keep only "
        "durable facts about the user, preferences, plans, promises, or a "
        "meaningful shared event. Never record greetings, small talk, or "
        "Ani's own filler, and never invent people, names, or identities.\n\n"
        "Output ONLY a JSON object with exactly these keys:\n"
        '- "content": one self-contained sentence in the conversation\'s '
        "language, or null when nothing is worth keeping.\n"
        '- "topic": a short label, or null.\n'
        '- "keywords": 1-5 short search terms, or [].\n\n'
        f"Scene: {context.scene.strip()}\n"
        f"Dialogue:\n{dialogue}\n\n"
        "JSON:"
    )


def parse_memory_proposal(raw: str | dict[str, Any]) -> dict[str, Any] | None:
    """Return a normalized proposal, or ``None`` when nothing is worth keeping.

    ``content`` is required; a null/blank content means the model abstained.
    ``topic`` and ``keywords`` are optional and cleaned of blanks.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, dict):
        return None

    content = raw.get("content")
    if not isinstance(content, str) or not content.strip():
        return None

    topic = raw.get("topic")
    topic = topic.strip() if isinstance(topic, str) and topic.strip() else None

    keywords = raw.get("keywords", ())
    if isinstance(keywords, str):
        keywords = keywords.split()
    if not isinstance(keywords, (list, tuple)):
        keywords = ()
    cleaned = tuple(
        dict.fromkeys(
            str(keyword).strip() for keyword in keywords if str(keyword).strip()
        )
    )

    return {"content": content.strip(), "topic": topic, "keywords": cleaned}


class MemoryState:
    name = "memory"
    criteria = "An important event worth remembering."
    threshold = 90

    def __init__(
        self,
        memory: Memory,
        *,
        model: str = LLM,
        chat_fn: Callable[..., Any] = chat,
    ) -> None:
        self._memory = memory
        self._model = model
        self._chat = chat_fn

    def update(self, context: Context) -> None:
        """Ask the model for one memory and write it through ``remember``."""
        proposal = self._propose(context)
        if proposal is None:
            return
        self._memory.remember(
            proposal["content"],
            topic=proposal["topic"],
            keywords=proposal["keywords"],
            with_whom=context.with_whom,
        )

    def _propose(self, context: Context) -> dict[str, Any] | None:
        try:
            response = self._chat(
                model=self._model,
                messages=[{"role": "user", "content": build_memory_prompt(context)}],
                format="json",
                options={"temperature": 0.2, "num_predict": 200},
            )
            return parse_memory_proposal(response.message.content)
        except Exception:  # extraction is best-effort; chat must keep working
            logger.debug("memory proposal skipped", exc_info=True)
            return None


class SessionState:
    name = "session"
    criteria = "A meaningful change in the current scene."
    threshold = 90

    def update(self, context: Context) -> None: ...


class RelationshipState:
    name = "relationship"
    criteria = "A meaningful change in relationships."
    threshold = 90

    def update(self, context: Context) -> None: ...


def notice(context: Context, *, memory: Memory) -> None:
    states: tuple[State, ...] = (
        MemoryState(memory),
        SessionState(),
        RelationshipState(),
    )
    for state in states:
        response = systemone(
            model=SYSTEM_ONE_MODEL,
            state={
                "scene": context.scene,
                "context": {},
                "current_dialogue": dict(context.dialogue),
            },
            questions={
                state.name: {
                    "type": "noul",
                    "instructions": (
                        f"Based on the provided context, "
                        f"Should I update my {state.name} state? "
                    ),
                }
            },
        )

        answer = response.answers[state.name]

        if not isinstance(answer, SystemOneNoulAnswer):
            raise TypeError(f"Expected Noul answer for {state.name}")  # 收窄

        if answer.noul >= NOTICE_THRESHOLD:
            state.update(context)
