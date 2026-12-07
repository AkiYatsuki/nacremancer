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
# The threshold itself is *not* shared: each state is calibrated against its own
# labelled set, because what counts as "worth updating" differs per state.
#
# - memory: ``scripts/eval_memory_notice.py`` (stable across 3 runs). 1.85 gives
#   precision 1.00 / recall 0.89; memory is append-only, so it prefers precision.
# - session: ``scripts/eval_session_notice.py`` (32 labelled dialogues, stable
#   across 3 runs). Reusing memory's 1.85 drops session recall to 0.12; 1.65
#   gives precision 0.93 / recall 0.81 / f1 0.87, so the scene gate uses it.
# - relationship: not yet calibrated; reuses the memory threshold as a placeholder.
MEMORY_SCORE_THRESHOLD = 1.85
SESSION_SCORE_THRESHOLD = 1.65
RELATIONSHIP_SCORE_THRESHOLD = MEMORY_SCORE_THRESHOLD

# Back-compat alias: the original single shared constant.
STATE_SCORE_THRESHOLD = MEMORY_SCORE_THRESHOLD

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


class Gate(Protocol):
    """Decides, for a batch of states, which ones should update.

    A gate is the only place that talks to the scoring model, so adding a new
    state never means editing ``notice`` — a gate derives each state's question
    from its ``name``/``criteria`` and returns one decision per state.
    """

    def decide(self, context: Context, states: Sequence[State]) -> dict[str, bool]: ...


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
    """Ani-specific scene prompt that decides AND rewrites in one call.

    A companion tracks "what is happening now", not user facts (memory) and not
    inferred traits/mood. ``update`` is grounded in present, stated changes only,
    and the rewritten scene is returned in the same JSON so one call does both.
    """
    dialogue = _render_dialogue(context.dialogue) or "(empty)"
    current = context.scene.strip() or "(unknown)"
    return (
        "You maintain Ani's current scene: ONE short sentence describing what is "
        "going on RIGHT NOW and who Ani is talking to. Ani is a companion, so the "
        "scene is about the present interaction, not the user's biography.\n\n"
        "Update the scene when the latest line changes what is happening now or "
        "next in this interaction: someone new joins or leaves, the place changes, "
        "an activity/task starts or ends, or they explicitly shift to a new shared "
        "activity now. A SHORT line that starts or ends an activity, moves the pair, "
        "or brings someone in/out still counts as a change.\n\n"
        "Do NOT update for moods, feelings, weather, small talk, questions, jokes, "
        "rhetorical lines, or a one-off topic. Do NOT treat a past event or a "
        "far-away plan as a scene change. Do NOT invent a place, person, or event "
        "the user did not state. When unsure, do not update.\n\n"
        "Examples:\n"
        '  "let\'s move to the kitchen" -> '
        '{"update": true, "scene": "In the kitchen with the user."}\n'
        '  "I\'m in bed now" -> '
        '{"update": true, "scene": "In bed, talking with the user."}\n'
        '  "okay, the movie\'s starting" -> '
        '{"update": true, "scene": "Watching a movie with the user."}\n'
        '  "just got off work, heading home" -> '
        '{"update": true, "scene": "The user is heading home after work."}\n'
        '  "switching to studying now" -> '
        '{"update": true, "scene": "The user is studying for an exam."}\n'
        '  "back to the compiler" -> '
        '{"update": true, "scene": "Working on the compiler with the user."}\n'
        '  "I\'m cooking dinner" -> '
        '{"update": true, "scene": "The user is cooking dinner."}\n'
        '  "my meeting just started" -> '
        '{"update": true, "scene": "The user is in a meeting."}\n'
        '  "im sleepy" -> {"update": false, "scene": null}\n'
        '  "what\'s the weather?" -> {"update": false, "scene": null}\n'
        '  "your voice is nice" -> {"update": false, "scene": null}\n\n'
        "Output ONLY JSON with keys: update (bool), scene (string or null).\n\n"
        f"Current scene: {current}\n"
        f"Dialogue:\n{dialogue}\n\n"
        "JSON:"
    )


def parse_scene_proposal(raw: str | dict[str, Any]) -> str | None:
    """Return the rewritten scene, or ``None`` when Ani should not update.

    Honours an optional ``update`` flag (default ``True`` for back-compat): when
    it is false, or ``scene``/``description`` is null/blank, treat the scene as
    unchanged and return ``None``.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, dict):
        return None
    if raw.get("update", True) is False:
        return None

    scene = raw.get("scene", raw.get("description"))
    if not isinstance(scene, str) or not scene.strip():
        return None
    return scene.strip()


class MemoryState:
    name = "memory"
    criteria = MEMORY_CRITERIA
    threshold = MEMORY_SCORE_THRESHOLD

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
    threshold = SESSION_SCORE_THRESHOLD
    # Session fuses gate + rewrite into one LLM call, so it is not sent through
    # the shared score gate (that would double-score it).
    self_gating = True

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
        """Decide and rewrite the scene in ONE LLM call, then write it back.

        ``_propose`` returns the new scene only when the model decided to update
        (``update: true``); a false/blank decision returns ``None`` and leaves the
        scene untouched. The only session interaction is the write IO.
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
    threshold = RELATIONSHIP_SCORE_THRESHOLD

    def update(self, context: Context) -> None: ...


class SystemOneScoreGate:
    """Score every state's 0-4 question in ONE ``systemone`` call.

    Batching matters: the previous per-state loop issued one model call per
    state. One call carries all the questions, so N states cost 1 inference.
    """

    def __init__(
        self, *, model: str = SYSTEM_ONE_MODEL, systemone_fn=systemone
    ) -> None:
        self._model = model
        self._systemone = systemone_fn

    def decide(self, context: Context, states: Sequence[State]) -> dict[str, bool]:
        if not states:
            return {}
        questions = {
            state.name: build_score_question(state.name, state.criteria)
            for state in states
        }
        response = self._systemone(
            model=self._model,
            state={
                "scene": context.scene,
                "context": {},
                "current_dialogue": dict(context.dialogue),
            },
            questions=questions,
        )
        decisions: dict[str, bool] = {}
        for state in states:
            answer = response.answers[state.name]
            if not isinstance(answer, SystemOneScoreAnswer):
                raise TypeError(f"Expected Score answer for {state.name}")
            decisions[state.name] = answer.score >= state.threshold
        return decisions


def default_states(
    *, memory: Memory | None = None, session: Session | None = None
) -> list[State]:
    """Compose the built-in states. Adding a state is a one-line append here
    (or pass an explicit ``states`` list to :func:`notice`)."""
    states: list[State] = []
    if memory is not None:
        states.append(MemoryState(memory))
    if session is not None:
        states.append(SessionState(session))
    states.append(RelationshipState())
    return states


def notice(
    context: Context,
    *,
    memory: Memory | None = None,
    session: Session | None = None,
    states: Sequence[State] | None = None,
    gate: Gate | None = None,
) -> None:
    """Run the gate once for all states, then update the ones it selects.

    ``states`` is caller-supplied so new state types need no change here;
    ``gate`` is pluggable so the scoring strategy can be swapped (e.g. a
    choice or LLM gate) without touching the loop.
    """
    if states is None:
        states = default_states(memory=memory, session=session)
    gate = gate or SystemOneScoreGate()

    # Self-gating states fuse decide+act into one call and are run directly;
    # the rest share a single batched score call.
    gated = [state for state in states if not getattr(state, "self_gating", False)]
    self_gating = [state for state in states if getattr(state, "self_gating", False)]

    if gated:
        decisions = gate.decide(context, gated)
        for state in gated:
            if decisions.get(state.name):
                state.update(context)
    for state in self_gating:
        state.update(context)
