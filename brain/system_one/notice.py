import json
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

from ollama import SystemOneScoreAnswer, chat, systemone

from brain. import Memory
from brain..attribution import normalize_attribution
from brain.relationship_extractor import extract_json
from config.models import LLM, SYSTEM_ONE_MODEL
from relationship import Relationship
from relationship.registry import REGISTRY
from relationship.state import DIMENSION_RANGES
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
    """One turn's inputs for the notice stage.

    ``history`` is the recent multi-round window (oldest first, ``role`` /
    ``content``), so a short line can be read against the turns it depends on
    ("he just left" only means something if someone was here). ``dialogue`` is
    the latest exchange as ``speaker -> text`` and is the fallback when no
    history is supplied. ``previous`` carries the last known state render
    (scene, relationship) so a state can compare this turn against it.
    """

    scene: str
    dialogue: Mapping[str, str] = field(default_factory=dict)
    history: Sequence[Mapping[str, Any]] = ()
    previous: Mapping[str, str] = field(default_factory=dict)
    with_whom: str | None = None
    importance: float | None = None

    def render_dialogue(self) -> str:
        """Dialogue text for prompts; history wins when present."""
        if self.history:
            return _render_turns(self.history)
        return _render_dialogue(self.dialogue)

    def latest_user_text(self) -> str:
        """Newest user line, used as the recall query for memory."""
        for turn in reversed(list(self.history)):
            if turn.get("role") == "user":
                text = str(turn.get("content", "")).strip()
                if text:
                    return text
        return str(self.dialogue.get("User", "")).strip()

    @classmethod
    def from_turns(
        cls,
        history: Sequence[Mapping[str, Any]],
        *,
        scene: str,
        with_whom: str | None = None,
        previous: Mapping[str, str] | None = None,
    ) -> "Context":
        """Build a context from an immutable turn snapshot plus live state.

        The notice worker snapshots ``history`` on the main thread, so a later
        turn cannot leak into an earlier notice, but passes the *current* scene
        and previous state read when the worker actually runs. That way each
        notice sees the result of the notice before it instead of a stale
        snapshot taken at enqueue time.
        """
        history = tuple(history)
        dialogue: dict[str, str] = {}
        for turn in history:
            role = turn.get("role")
            if role == "user":
                dialogue["User"] = str(turn.get("content", "")).strip()
            elif role == "assistant":
                dialogue["Ani"] = str(turn.get("content", "")).strip()
        return cls(
            scene=scene,
            dialogue=dialogue,
            history=history,
            previous=dict(previous or {}),
            with_whom=with_whom,
        )

    @classmethod
    def from_session(
        cls,
        session: Session,
        *,
        rounds: int = 3,
        previous: Mapping[str, str] | None = None,
    ) -> "Context":
        """Build a context from a session's scene and recent turns.

        Uses :meth:`Session.context` rather than the prompt window so a trimmed
        window never starves the states; ``dialogue`` is kept as the fallback
        shape older prompts expect. ``previous`` is the last known state render
        (scene, relationship) the states compare this turn against.
        """
        scene = session.scene()
        return cls.from_turns(
            session.context(rounds=rounds),
            scene=scene.description,
            with_whom=scene.who,
            previous=previous,
        )

    def state(self) -> dict[str, Any]:
        """The ``systemone`` state payload, shared by the gate and the eval."""
        dialogue = list(self.history) if self.history else dict(self.dialogue)
        return {
            "scene": self.scene,
            "context": dict(self.previous),
            "current_dialogue": dialogue,
        }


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


_SPEAKERS = {"user": "User", "assistant": "Ani"}


def _render_dialogue(dialogue: Mapping[str, str]) -> str:
    lines: list[str] = []
    for speaker, text in dialogue.items():
        text = str(text).strip()
        if text:
            lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def _render_turns(turns: Sequence[Mapping[str, Any]]) -> str:
    """Render a multi-round window (oldest first) as speaker-labelled lines."""
    lines: list[str] = []
    for turn in turns:
        text = str(turn.get("content", "")).strip()
        if not text:
            continue
        role = str(turn.get("role", "")).strip().lower()
        lines.append(f"{_SPEAKERS.get(role, role.title() or '?')}: {text}")
    return "\n".join(lines)


def _render_previous(
    previous: Mapping[str, str], *, skip_scene: str | None = None
) -> str:
    """Render the last known state; skips a scene line identical to ``skip_scene``."""
    lines: list[str] = []
    for key, value in previous.items():
        text = str(value).strip()
        if not text:
            continue
        if key == "scene" and skip_scene is not None and text == skip_scene.strip():
            continue
        lines.append(f"{key.replace('_', ' ').title()}: {text}")
    return "\n".join(lines)


def build_memory_prompt(context: Context, *, known: Sequence[str] = ()) -> str:
    """Build the persona-free prompt that asks for one memory entry.

    ``known`` is the recall result for this turn. When the user repeats or
    corrects something already stored, the model can answer ``known`` (skip) or
    ``contradict`` (store the correction) instead of appending a duplicate.
    """
    dialogue = context.render_dialogue() or "(empty)"
    known_block = ""
    if known:
        known_block = (
            "Already remembered about the user (do NOT store these again):\n"
            + "\n".join(f"- {text}" for text in known)
            + "\n\n"
            'If the user is only repeating one of these, set "decision": "known". '
            'If the user corrects one of these, set "decision": "contradict" and '
            "write the corrected sentence.\n\n"
        )
    return (
        "You keep Ani's long-term memory about the user and Ani herself.\n\n"
        "Keep at most one thing Ani should recall later:\n"
        "- a fact the user states about themselves (name, birthday, allergy, pet, job, routine)\n"
        "- a preference or dislike\n"
        "- a plan or promise\n"
        "- an ongoing project\n"
        "- a meaningful event or emotional experience of the user or of Ani\n\n"
        "Roles are NOT identical: speaker is who said it; experiencer is whose "
        "thought, feeling, or event it is; actor is who acted; subject is whose "
        "experience or state the memory describes. Quoted speech or first-person "
        "words do not decide the experiencer by themselves.\n\n"
        "Ignore greetings, small talk, filler, transient moods, jokes, and facts "
        "that Ani should not keep. Do not invent details.\n\n"
        'Write "content" as one short third-person sentence naming the actual '
        'subject, e.g. "User loves jazz, especially Coltrane." or "Ani felt '
        'overwhelmed after learning she is a creation." If nothing qualifies, '
        "content is null.\n\n"
        'Output ONLY JSON with keys: decision ("new" | "known" | "contradict"), '
        "content, topic, keywords, and optional speaker, experiencer, actor, "
        'subject (each "ani", "user", or null when unclear).\n\n'
        + known_block
        + f"Scene: {context.scene.strip()}\n"
        + f"Dialogue:\n{dialogue}\n\n"
        + "JSON:"
    )


def parse_memory_proposal(raw: str | dict[str, Any]) -> dict[str, Any] | None:
    """Return a normalized proposal, or ``None`` when nothing is worth keeping.

    ``content`` is required; a null/blank content means the model abstained.
    ``topic`` and ``keywords`` are optional and cleaned of blanks. ``decision``
    is ``new`` / ``known`` / ``contradict``; ``known`` with content means the
    model is correcting a stored memory, so the caller still writes it.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw, dict):
        return None

    decision = raw.get("decision")
    decision = (
        decision.strip().lower()
        if isinstance(decision, str) and decision.strip()
        else "new"
    )

    content = raw.get("content")
    # Blank content means the model abstained, including ``known`` with null.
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

    result: dict[str, Any] = {
        "content": content.strip(),
        "topic": topic,
        "keywords": cleaned,
        "decision": decision,
    }
    # Attribution keys are only present when the model supplied them, keeping
    # the legacy proposal shape unchanged for existing callers.
    for key in ("speaker", "experiencer", "actor", "subject"):
        if key in raw:
            value = normalize_attribution(raw.get(key))
            if value is not None:
                result[key] = value
    return result


def _normalize(text: str) -> str:
    return " ".join(text.lower().split()).rstrip(".")


def _covered(content: str, known: Sequence[str]) -> bool:
    """True when ``content`` only restates something already stored."""
    normalized = _normalize(content)
    return any(normalized == _normalize(item) for item in known)


def build_scene_prompt(context: Context) -> str:
    """Ani-specific scene prompt that decides AND rewrites in one call.

    A companion tracks "what is happening now", not user facts (memory) and not
    inferred traits/mood. ``update`` is grounded in present, stated changes only,
    and the rewritten scene is returned in the same JSON so one call does both.
    """
    dialogue = context.render_dialogue() or "(empty)"
    current = context.scene.strip() or "(unknown)"
    previous = _render_previous(context.previous, skip_scene=context.scene)
    previous_block = f"Previous state:\n{previous}\n\n" if previous else ""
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
        + previous_block
        + f"Current scene: {current}\n"
        + f"Dialogue:\n{dialogue}\n\n"
        + "JSON:"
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
        use_recall: bool = True,
        experience_queue: Any = None,
    ) -> None:
        self._memory = memory
        self._model = model
        self._chat = chat_fn
        self._use_recall = use_recall
        self._experience_queue = experience_queue

    def update(self, context: Context) -> None:
        """Recall what is already known, then write only new/corrected info."""
        known = self._recall_known(context)
        logger.debug(
            "memory | query=%r known=%d",
            context.latest_user_text(),
            len(known),
        )
        proposal = self._propose(context, known=known)
        if proposal is None:
            logger.debug("memory | abstain")
            return
        # ``known`` with content is a correction the model wants stored; only
        # skip when the content merely restates a stored memory verbatim.
        if proposal["decision"] == "known" and _covered(proposal["content"], known):
            logger.debug("memory | skip duplicate | %s", proposal["content"])
            return
        logger.debug(
            "memory | write decision=%s topic=%r | %s",
            proposal["decision"],
            proposal["topic"],
            proposal["content"],
        )
        attribution = {
            key: proposal[key]
            for key in ("speaker", "experiencer", "actor", "subject")
            if proposal.get(key) is not None
        }
        experience = None
        if self._experience_queue is not None and self._shares_store():
            experience = {
                "importance": self._experience_importance(context),
                **attribution,
            }
        memory_id = self._memory.remember(
            proposal["content"],
            topic=proposal["topic"],
            keywords=proposal["keywords"],
            with_whom=context.with_whom,  # [WARN] 可能有问题, with whom 应该交给session来实现.
            experience=experience,
            **attribution,
        )
        if self._experience_queue is not None and experience is None:
            self._capture_experience(context, proposal, memory_id)

    def _experience_importance(self, context: Context) -> float:
        if context.importance is not None:
            return float(context.importance)
        return float(self.threshold)

    def _shares_store(self) -> bool:
        memory_path = getattr(self._memory, "path", None)
        queue_path = getattr(self._experience_queue, "path", None)
        if memory_path is None or queue_path is None:
            return False
        try:
            return Path(memory_path).resolve() == Path(queue_path).resolve()
        except OSError:
            return False

    def _capture_experience(
        self, context: Context, proposal: dict[str, Any], memory_id: str
    ) -> None:
        """Queue through a separate store when it is not the memory's DB."""
        if self._experience_queue is None:
            return
        self._experience_queue.enqueue(
            proposal["content"],
            importance=self._experience_importance(context),
            source_id=memory_id,
            topic=proposal["topic"],
            keywords=proposal["keywords"],
            with_whom=context.with_whom,
            **{
                key: proposal[key]
                for key in ("speaker", "experiencer", "actor", "subject")
                if proposal.get(key) is not None
            },
        )

    def _recall_known(self, context: Context) -> tuple[str, ...]:
        """Stored memories relevant to this turn, so the model can dedupe."""
        if not self._use_recall:
            return ()
        query = context.latest_user_text()
        if not query:
            return ()
        try:
            entries = self._memory.recall(query, limit=3, with_whom=context.with_whom)
            if not entries and context.with_whom:
                entries = self._memory.recall("", limit=3, with_whom=context.with_whom)
        except Exception:  # recall is best-effort; never block the write path
            logger.debug("memory recall skipped", exc_info=True)
            return ()
        return tuple(entry.content for entry in entries)

    def _propose(
        self, context: Context, *, known: Sequence[str] = ()
    ) -> dict[str, Any] | None:
        try:
            response = self._chat(
                model=self._model,
                messages=[
                    {
                        "role": "user",
                        "content": build_memory_prompt(context, known=known),
                    }
                ],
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
            logger.debug("session | no change")
            return
        logger.debug("session | scene -> %s", proposal)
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


def build_relationship_prompt(context: Context) -> str:
    """Build the relationship proposal prompt from the context.

    Unlike the standalone extractor, this also lets the model update *what kind*
    of relationship this is: it may add or change assessments (friend, a
    candidate romantic partner, an ended bond). Activation of types that require
    mutual explicit confirmation is deliberately out of scope: the model may at
    most propose them as ``candidate``. Evidence ids and confirmations are never
    requested here; the domain rejects proposals it cannot verify.
    """
    dialogue = context.render_dialogue() or "(empty)"
    previous = _render_previous(context.previous, skip_scene=context.scene)
    previous_block = f"Current relationship state:\n{previous}\n\n" if previous else ""
    ranges = ", ".join(
        f"{name} [{low}..{high}]" for name, (low, high) in DIMENSION_RANGES.items()
    )
    types = ", ".join(sorted(REGISTRY))
    return (
        "You maintain Ani's impression of her relationship with the user. Read the "
        "conversation and output ONE JSON object describing only what changed. Do "
        "not roleplay, explain, or add prose.\n\n"
        "Ani's own feelings (subjective dimensions), allowed names and ranges: "
        + ranges
        + ". Include a dimension only when the dialogue gives evidence for it.\n\n"
        f"Relationship types: {types}. Update an assessment when the dialogue "
        "changes what kind of relationship this is:\n"
        "- status 'candidate': Ani thinks it might be this type but nothing is "
        "established yet.\n"
        "- status 'active': only 'friend' may become active from behaviour alone; "
        "use basis 'behavioral_inference'. Types that require mutual explicit "
        "confirmation (for example romantic_partner) must NOT become active here: "
        "propose them as 'candidate' at most.\n"
        "- status 'ended': only when the dialogue explicitly ends that bond. Never "
        "infer an ending from silence or a short reply.\n"
        "Give each assessment a short 'basis'. Allowed keys: dimension_updates, "
        "relationship_assessments, reason. Do NOT output confirmations, "
        "evidence_ids, or other_attitude_estimate.\n\n"
        "Do NOT invent a relationship type the user did not imply, and do not turn "
        "affection into romance. When unsure, do not update.\n\n"
        "Schema example:\n"
        '{"relationship_assessments": [{"type_id": "friend", "status": '
        '"active", "basis": "behavioral_inference", "confidence": 0.7}], '
        '"reason": "they started treating each other as friends"}\n\n'
        "Dimensions and assessments not listed below are unknown.\n\n"
        + previous_block
        + f"Scene: {context.scene.strip() or '(unknown)'}\n"
        + f"Dialogue:\n{dialogue}\n\n"
        + "JSON:"
    )


def parse_relationship_proposal(
    raw: str | dict[str, Any],
) -> dict[str, Any] | None:
    """Return the parsed proposal object, or ``None`` when nothing is usable.

    Only JSON shape is checked here; range/evidence validation belongs to
    ``Relationship.apply_proposal``.
    """
    if isinstance(raw, dict):
        return raw
    return extract_json(raw)


class RelationshipState:
    name = "relationship"
    criteria = RELATIONSHIP_CRITERIA
    threshold = RELATIONSHIP_SCORE_THRESHOLD
    # Like session, this fuses decide + write into one extraction call: the
    # model itself decides which dimensions changed, so it is not sent through
    # the shared score gate.
    self_gating = True

    def __init__(
        self,
        relationship: Relationship,
        *,
        target_id: str,
        owner_id: str | None = None,
        model: str = LLM,
        chat_fn: Callable[..., Any] = chat,
    ) -> None:
        self._relationship = relationship
        self._target_id = target_id
        self._owner_id = owner_id
        self._model = model
        self._chat = chat_fn

    def update(self, context: Context) -> None:
        """Ask the model for a proposal and commit it through the domain.

        The domain is the only writer: ``apply_proposal`` validates ranges and
        evidence, then applies the partial update atomically. A rejected or
        unparsable proposal is swallowed so chat keeps working.
        """
        proposal = self._propose(context)
        if proposal is None:
            logger.debug("relationship | no proposal")
            return
        logger.debug("relationship | apply %s", proposal)
        try:
            self._relationship.apply_proposal(
                self._target_id, proposal, owner_id=self._owner_id
            )
        except Exception:  # validation/extraction is best-effort
            logger.debug("relationship proposal skipped", exc_info=True)

    def _propose(self, context: Context) -> dict[str, Any] | None:
        try:
            response = self._chat(
                model=self._model,
                messages=[
                    {"role": "user", "content": build_relationship_prompt(context)}
                ],
                format="json",
                options={"temperature": 0.2, "num_predict": 500},
            )
            return parse_relationship_proposal(response.message.content)
        except Exception:  # extraction is best-effort; chat must keep working
            logger.debug("relationship proposal skipped", exc_info=True)
            return None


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
        self.last_scores = {}
        if not states:
            return {}
        questions = {
            state.name: build_score_question(state.name, state.criteria)
            for state in states
        }
        response = self._systemone(
            model=self._model,
            state=context.state(),
            questions=questions,
        )
        decisions: dict[str, bool] = {}
        scores: dict[str, float] = {}
        for state in states:
            answer = response.answers[state.name]
            if not isinstance(answer, SystemOneScoreAnswer):
                raise TypeError(f"Expected Score answer for {state.name}")
            passed = answer.score >= state.threshold
            decisions[state.name] = passed
            scores[state.name] = float(answer.score)
            logger.debug(
                "gate | %s score=%.2f threshold=%.2f -> %s",
                state.name,
                answer.score,
                state.threshold,
                "update" if passed else "skip",
            )
        self.last_scores = scores
        return decisions


def default_states(
    *,
    memory: Memory | None = None,
    session: Session | None = None,
    relationship: Relationship | None = None,
    target_id: str | None = None,
    owner_id: str | None = None,
    experience_queue: Any = None,
) -> list[State]:
    """Compose the built-in states. Adding a state is a one-line append here
    (or pass an explicit ``states`` list to :func:`notice`).

    ``relationship`` needs an explicit ``target_id`` (the subject the record is
    for); without it the relationship state is skipped rather than guessing.
    """
    states: list[State] = []
    if memory is not None:
        states.append(MemoryState(memory, experience_queue=experience_queue))
    if session is not None:
        states.append(SessionState(session))
    if relationship is not None and target_id is not None:
        states.append(
            RelationshipState(relationship, target_id=target_id, owner_id=owner_id)
        )
    return states


def notice(
    context: Context,
    *,
    memory: Memory | None = None,
    session: Session | None = None,
    relationship: Relationship | None = None,
    target_id: str | None = None,
    owner_id: str | None = None,
    experience_queue: Any = None,
    states: Sequence[State] | None = None,
    gate: Gate | None = None,
    max_workers: int = 1,
    before_lane: Callable[[], None] | None = None,
) -> None:
    """Run the gate once for all states, then update the ones it selects.

    ``states`` is caller-supplied so new state types need no change here;
    ``gate`` is pluggable so the scoring strategy can be swapped (e.g. a
    choice or LLM gate) without touching the loop.

    ``max_workers`` caps how many states call the model at once. The default is
    **1**: the states share the one local model the chat reply uses, and
    measurements showed concurrent notice requests starve the next reply
    (first-token latency 0.15s -> ~2.4s with one extra request in flight, ~6.9s
    with three). Raise it only together with ``OLLAMA_NUM_PARALLEL`` so a slot
    is always left for the reply.

    ``before_lane`` runs before each state's model call, so the caller can make
    notice yield to the user (e.g. wait until the reply is no longer generating
    on the same model).
    """
    if states is None:
        states = default_states(
            memory=memory,
            session=session,
            relationship=relationship,
            target_id=target_id,
            owner_id=owner_id,
            experience_queue=experience_queue,
        )
    gate = gate or SystemOneScoreGate()

    # Self-gating states fuse decide+act into one call and are run directly;
    # the rest share a single batched score call.
    gated = [state for state in states if not getattr(state, "self_gating", False)]
    self_gating = [state for state in states if getattr(state, "self_gating", False)]

    def run_gated() -> None:
        if before_lane is not None:
            before_lane()
        start = time.perf_counter()
        decisions = gate.decide(context, gated)
        scores = getattr(gate, "last_scores", {}) or {}
        for state in gated:
            if decisions.get(state.name):
                score = scores.get(state.name)
                state.update(
                    context
                    if score is None
                    else replace(context, importance=float(score))
                )
        logger.debug(
            "notice | gated %s in %.1fs",
            [state.name for state in gated],
            time.perf_counter() - start,
        )

    def run_state(state: State) -> None:
        if before_lane is not None:
            before_lane()
        start = time.perf_counter()
        try:
            state.update(context)
        finally:
            logger.debug(
                "notice | %s in %.1fs", state.name, time.perf_counter() - start
            )

    lanes: list[Callable[[], None]] = []
    if gated:
        lanes.append(run_gated)
    for state in self_gating:
        lanes.append(lambda state=state: run_state(state))

    if not lanes:
        return

    started = time.perf_counter()
    workers = min(max_workers, len(lanes))
    if workers > 1:
        with ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="notice"
        ) as pool:
            for future in [pool.submit(lane) for lane in lanes]:
                future.result()
    else:
        for lane in lanes:
            lane()
    logger.debug("notice | all lanes done in %.1fs", time.perf_counter() - started)
