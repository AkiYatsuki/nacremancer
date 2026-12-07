import json
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from ollama import SystemOneScoreAnswer, chat, systemone

from brain.memory import Memory
from config.models import LLM, SYSTEM_ONE_MODEL
from session.session import Session

logger = logging.getLogger(__name__)

# Score scale shared by every state: 0 = definitely skip, 4 = definitely update.
# On the labelled set in ``scripts/eval_memory_notice.py`` (stable across 3
# runs), 1.85 gives precision 1.00 / recall 0.89 while 1.70 admits two junk
# entries. Memory is append-only, so the gate prefers precision.
STATE_SCORE_THRESHOLD = 1.85

MEMORY_CRITERIA = (
    "Definitely forget: a greeting, filler, or passing remark.",
    "Probably forget: a minor detail with no lasting value.",
    "Unsure: might matter, but not clearly.",
    "Probably remember: a fact, preference, plan, or event that matters later.",
    "Definitely remember: a major life event or a strong, durable fact.",
)

SESSION_CRITERIA = (
    "No change: the scene is exactly as before.",
    "Probably no change: a trivial detail only.",
    "Unsure: the scene might have shifted.",
    "Probably changed: a meaningful change in the current scene.",
    "Definitely changed: a major change in the current scene.",
)

RELATIONSHIP_CRITERIA = (
    "No change: the relationship is exactly as before.",
    "Probably no change: nothing that affects the relationship.",
    "Unsure: something might have shifted.",
    "Probably changed: a meaningful change in the relationship.",
    "Definitely changed: a major change in the relationship.",
)


@dataclass(frozen=True)
class Context:
    scene: str
    dialogue: Mapping[str, str]
    with_whom: str | None = None


class State(Protocol):
    name: str
    criteria: Sequence[str]
    threshold: float

    def update(self, context: Context) -> None: ...


def build_score_question(name: str, criteria: Sequence[str]) -> dict[str, Any]:
    """Build the 0-4 score question the gate uses; shared with the tuning script."""
    return {
        "type": "score",
        "instructions": (
            f"Based on the provided context, should Ani update her "
            f"{name} state? Rate how much this dialogue is worth updating."
        ),
        "criteria": list(criteria),
    }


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
        "You keep Ani's long-term memory about the user. Read only the user's lines.\n\n"
        "Keep at most one thing Ani should recall later:\n"
        "- a fact the user states about themselves (name, birthday, allergy, pet, job, routine)\n"
        "- a preference or dislike\n"
        "- a plan or promise\n"
        "- an ongoing project\n"
        "- a meaningful event that happened to the user\n\n"
        "Ignore greetings, small talk, filler, transient moods, jokes, and anything "
        "that is only about Ani. If the user states their name, record it. Do not "
        "invent details the user did not state.\n\n"
        'Write "content" as one short third-person sentence about the user, e.g. '
        '"User loves jazz, especially Coltrane." If nothing qualifies, content is null. '
        "Do not describe Ani or the conversation itself.\n\n"
        "Output ONLY JSON with keys: content, topic, keywords.\n\n"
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


def build_scene_prompt(context: Context) -> str:
    """Build the persona-free prompt that asks for the updated scene.

    The scene is one short sentence: what is going on now and who Ani is talking
    to. Only concrete changes (a new participant, a new place, a new task) should
    rewrite it; unchanged facts stay as-is and no emotion is inferred here.
    """
    dialogue = _render_dialogue(context.dialogue) or "(empty)"
    current = context.scene.strip() or "(unknown)"
    return (
        "You maintain Ani's current scene: one short sentence describing what is "
        "going on right now and who she is talking to.\n\n"
        "Given the current scene and the latest dialogue, write the updated scene. "
        "Only reflect concrete changes: a new person joined, the topic or task "
        "changed, or the setting changed. Keep unchanged facts as-is. Do not infer "
        "emotion and do not invent events. Keep it to one concise sentence.\n\n"
        "If the scene has not meaningfully changed, return scene as null.\n\n"
        "Output ONLY JSON with key: scene.\n\n"
        f"Current scene: {current}\n"
        f"Dialogue:\n{dialogue}\n\n"
        "JSON:"
    )


def parse_scene_proposal(raw: str | dict[str, Any]) -> str | None:
    """Return the proposed scene sentence, or ``None`` when nothing changed.

    A null/blank ``scene`` (or ``description``) means the model abstained.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, dict):
        return None

    scene = raw.get("scene", raw.get("description"))
    if not isinstance(scene, str) or not scene.strip():
        return None
    return scene.strip()


class MemoryState:
    name = "memory"
    criteria = MEMORY_CRITERIA
    threshold = STATE_SCORE_THRESHOLD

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
            with_whom=context.with_whom,  # [WARN] 可能有问题, with whom 应该交给session来实现.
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


# Session state and Relationship state needs comparison. compare the current situation with previous session state or relationship.
class SessionState:
    name = "session"
    criteria = SESSION_CRITERIA
    threshold = STATE_SCORE_THRESHOLD

    def __init__(
        self,
        session: Session,
        *,
        model: str = LLM,
        chat_fn: Callable[..., Any] = chat,
    ) -> None:
        self._session = session
        self._model = model
        self._chat = chat_fn

    def update(self, context: Context) -> None:
        """Ask the model for an updated scene and write it through the session.

        The only session interaction is the write IO (``update_scene``); this
        state never touches the message history or scene internals directly.
        """
        proposal = self._propose(context)
        if proposal is None:
            return
        self._session.update_scene(description=proposal)

    def _propose(self, context: Context) -> str | None:
        try:
            response = self._chat(
                model=self._model,
                messages=[{"role": "user", "content": build_scene_prompt(context)}],
                format="json",
                options={"temperature": 0.2, "num_predict": 120},
            )
            return parse_scene_proposal(response.message.content)
        except Exception:  # extraction is best-effort; chat must keep working
            logger.debug("scene proposal skipped", exc_info=True)
            return None

    # [NOTE] Benchmark Tests:
    # if a third person joined the convo, will you be able to update the scene?
    # if you go to a different place, or switched to a different task going on, will scene update?


class RelationshipState:
    name = "relationship"
    criteria = RELATIONSHIP_CRITERIA
    threshold = STATE_SCORE_THRESHOLD

    def update(self, context: Context) -> None: ...


def notice(
    context: Context,
    *,
    memory: Memory | None = None,
    session: Session | None = None,
) -> None:
    states: list[State] = [RelationshipState()]
    if session is not None:
        states.insert(0, SessionState(session))
    if memory is not None:
        states.insert(0, MemoryState(memory))
    for state in states:
        response = systemone(
            model=SYSTEM_ONE_MODEL,
            state={
                "scene": context.scene,
                "context": {},
                "current_dialogue": dict(context.dialogue),
            },
            questions={state.name: build_score_question(state.name, state.criteria)},
        )

        answer = response.answers[state.name]

        if not isinstance(answer, SystemOneScoreAnswer):
            raise TypeError(f"Expected Score answer for {state.name}")  # 收窄

        if answer.score >= state.threshold:
            state.update(context)
