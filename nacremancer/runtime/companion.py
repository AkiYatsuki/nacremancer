"""Companion: composition root, one-turn orchestration and lifecycle.

One turn flows ``trim -> add_user -> record -> prompt -> speak -> add_assistant
-> notice.submit``. :meth:`Companion.open` builds the stores, session, speaker
and notice worker; :meth:`Companion.close` releases them in the order that
keeps the last turn persisted before the session boundary is reviewed.

This module is an action (imperative shell): business rules live in
``nacremancer.voice.reply``, ``nacremancer.system_one.notice``, ``session`` and
``relationship``; nothing below this layer imports it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone

import ollama
from fishaudio import FishAudio

from nacremancer.memory import Memory
from nacremancer.memory.dream_client import build_dream_model
from nacremancer.memory.dreaming import dream_facts
from nacremancer.person_profile import PersonProfileStore
from nacremancer.system_one.notice import Context, notice
from nacremancer.system_one.notice_worker import NoticeJob, NoticeWorker
from nacremancer import config
from nacremancer.config import LLM as CHAT_MODEL
from nacremancer.persona import current_persona
from nacremancer.relationship import Relationship
from nacremancer.relationship.render import (
    ensure_identity,
    ensure_record_after_interaction,
    inject_relationship_context,
    relationship_context,
    render_person_profile,
    run_session_boundary,
)
from nacremancer.runtime.foreground import ForegroundActivity
from nacremancer.runtime.recall_context import inject_recall
from nacremancer.session import continuity
from nacremancer.session.opening import build_opening_seed, inject_current_time, load_persona
from nacremancer.session.session import Session
from nacremancer.voice.playback import PlaybackWorker, FFplayPlayer as Player
from nacremancer.voice.reply import Speaker

logger = logging.getLogger(__name__)


def _run_session_dream(db_path, *, since) -> list[dict]:
    """Build one dream model and reuse it for the whole session-end run."""
    started = time.perf_counter()
    at = datetime.now().isoformat(timespec="milliseconds")
    logger.info("dream | session_end | model | at=%s building", at)
    model = build_dream_model()
    logger.info(
        "dream | session_end | model | at=%s ready model=%s build=%.3fs",
        datetime.now().isoformat(timespec="milliseconds"),
        getattr(model, "model", "") or type(model).__name__,
        time.perf_counter() - started,
    )
    return dream_facts(
        db_path,
        since=since,
        model=model,
        persons_dir=current_persona().persons_dir,
    )


def ephemeral_session_enabled() -> bool:
    """Whether this is a temporary session (``NACRE_MEMORY_WRITE=0``).

    Unset/blank or truthy defaults to a persistent session. A false value
    (``0``/``false``/``no``/``off``, e.g. from ``--env-file .env``) treats
    the session as temporary: it still reads long-term memory/relationship
    context, but writes neither memory, relationship, nor session continuity.
    """
    return not config.memory_write_enabled()


# How many recent exchanges the notice stage reads. Short lines ("he just left",
# "your turn") only make sense against the turns they refer back to.
NOTICE_ROUNDS = 3

USER_SUBJECT_ID = "subj_user"
USER_CHANNEL_ALIAS = "local"


def period_for(hour: int) -> str:
    """Coarse time-of-day bucket for the opening seed."""
    if hour < 5:
        return "deep night"
    if hour < 12:
        return "morning"
    if hour < 18:
        return "afternoon"
    return "evening"


def _prompt_with_recall(
    memory, messages: list[dict], query: str, *, with_whom: str | None = None
) -> list[dict]:
    """Inject memories relevant to the current user turn.

    ``with_whom`` scopes recall and lets meta questions (“what did we talk
    about last time?”) fall back to that person's most recent memories.
    """
    if memory is None:
        logger.debug("recall | memory unavailable; skipping query=%r", query)
        return messages
    try:
        entries = memory.recall(query, with_whom=with_whom)
        logger.debug(
            "recall | query=%r with_whom=%s entries=%d",
            query,
            with_whom,
            len(entries),
        )
        if entries:
            logger.debug(
                "recall | matches=%s",
                [
                    f"{entry.topic.display if entry.topic else 'untitled'}: "
                    f"{entry.content[:60]!r}"
                    for entry in entries
                ],
            )
        return inject_recall(messages, entries)
    except Exception:  # recall is best-effort
        logger.debug("recall injection failed", exc_info=True)
        return messages


def _with_relationship_context(
    relationship,
    messages: list[dict],
    *,
    target_id: str = USER_SUBJECT_ID,
    owner_id: str | None = None,
    agent_name: str | None = None,
) -> list[dict]:
    """Attach the current relationship state as a non-authoritative instruction."""
    if relationship is None:
        return messages
    persona = current_persona()
    owner_id = owner_id or persona.subject_id
    agent_name = agent_name or persona.name
    try:
        return inject_relationship_context(
            messages,
            relationship_context(
                relationship,
                target_id=target_id,
                owner_id=owner_id,
                agent_name=agent_name,
            ),
            agent_name=agent_name,
        )
    except Exception:  # context injection is best-effort
        logger.debug("relationship context injection failed", exc_info=True)
        return messages


def build_notice_context(
    job: NoticeJob,
    *,
    session: Session,
    relationship,
    target_id: str = USER_SUBJECT_ID,
    owner_id: str | None = None,
    agent_name: str | None = None,
) -> Context:
    """Worker-side context: frozen turns plus the current scene / relationship.

    Reading the live scene and relationship (rather than a snapshot taken at
    enqueue time) makes each notice see the previous notice's writes, which is
    what "what changed this turn" is supposed to compare against. The turn
    boundary itself comes only from the frozen job: ``new_turn`` is this turn's
    extraction target and ``history`` is context only.
    """
    persona = current_persona()
    owner_id = owner_id or persona.subject_id
    agent_name = agent_name or persona.name
    scene = session.scene()
    previous: dict[str, str] = {"scene": scene.description}
    if relationship is not None:
        try:
            previous["relationship"] = relationship_context(
                relationship,
                target_id=target_id,
                owner_id=owner_id,
                agent_name=agent_name,
            )
        except Exception:  # context render is best-effort
            logger.debug("relationship context unavailable for notice", exc_info=True)
    return Context.from_turns(
        job.history,
        new_turn=job.new_turn,
        scene=scene.description,
        with_whom=job.with_whom if job.with_whom is not None else scene.who,
        previous=previous,
        session_id=job.session_id or session.session_id,
        turn_id=job.turn_id,
    )


def make_notice_runner(
    *,
    session: Session,
    memory,
    relationship,
    target_id: str = USER_SUBJECT_ID,
    owner_id: str | None = None,
    agent_name: str | None = None,
    ephemeral: bool = False,
    max_workers: int | None = None,
    notice_fn=notice,
) -> Callable[[NoticeJob, Callable[[], None]], None]:
    """Build the ``run(job, before_lane)`` callback for :class:`NoticeWorker`.

    In ephemeral mode the context still renders the current relationship, but
    ``notice`` receives neither store, so no long-term state is written.
    """

    if max_workers is None:
        max_workers = config.notice_max_workers()
    persona = current_persona()
    owner_id = owner_id or persona.subject_id
    agent_name = agent_name or persona.name

    def run(job: NoticeJob, before_lane: Callable[[], None]) -> None:
        notice_fn(
            build_notice_context(
                job,
                session=session,
                relationship=relationship,
                target_id=target_id,
                owner_id=owner_id,
                agent_name=agent_name,
            ),
            memory=None if ephemeral else memory,
            session=session,
            relationship=None if ephemeral else relationship,
            target_id=target_id,
            owner_id=owner_id,
            max_workers=max_workers,
            before_lane=before_lane,
        )
        logger.debug("notice | done | scene=%r", session.scene().description)

    return run


def _warmup_chat_model() -> None:
    """Warm the chat model so the first reply doesn't pay the cold start."""
    ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "user", "content": "hi"}],
        options={"num_predict": 1},
        keep_alive="30m",
    )


def _open_memory(*, read_only: bool = False):
    # Memory is best-effort: chat keeps working if the store is unavailable.
    # Writes are driven by the companion cycle; chat only reads on each turn.
    try:
        return Memory(read_only=read_only)
    except Exception:
        logger.debug("memory unavailable; continuing without recall", exc_info=True)
        return None


def _open_relationship(*, ensure_subjects: bool = True, read_only: bool = False):
    # Relationship is best-effort too: chat keeps working if the domain store is
    # unavailable. Subjects are created at startup, but the durable record is only
    # created after the first real user input (§8.1). No MCP or model tool calls.
    try:
        relationship = Relationship(read_only=read_only)
    except Exception:
        logger.debug(
            "relationship store unavailable; continuing without it", exc_info=True
        )
        return None
    if not ensure_subjects:
        return relationship
    try:
        ensure_identity(
            relationship,
            owner_id=current_persona().subject_id,
            target_id=USER_SUBJECT_ID,
            platform=USER_CHANNEL_ALIAS,
            external_id=USER_SUBJECT_ID,
        )
    except Exception:  # subject setup is best-effort
        logger.debug("relationship subject setup failed", exc_info=True)
    return relationship


def _load_person_profile(
    persons_dir,
    *,
    person_id: str,
    relationship,
    owner_id: str,
    agent_name: str,
):
    """Load one Person Profile once and render it for the stable prefix."""
    try:
        store = PersonProfileStore(persons_dir, read_only=True)
        profile = store.load(person_id)
    except Exception:
        logger.debug("person profile unavailable", exc_info=True)
        return None, ""
    if profile is None:
        return None, ""
    record = None
    if relationship is not None:
        try:
            record = relationship.get_record(person_id, owner_id)
        except Exception:
            logger.debug("person profile relationship unavailable", exc_info=True)
    try:
        text = render_person_profile(
            profile, record, agent_name=agent_name
        )
    except Exception:
        logger.debug("person profile render failed", exc_info=True)
        return profile, ""
    return profile, text


class Companion:
    """Owns one running companion session: wiring, turns, and teardown."""

    def __init__(
        self,
        *,
        session: Session,
        memory,
        relationship,
        speaker: Speaker,
        worker: NoticeWorker,
        target_id: str = USER_SUBJECT_ID,
        owner_id: str | None = None,
        agent_name: str | None = None,
        notice_rounds: int = NOTICE_ROUNDS,
        ephemeral: bool = False,
        foreground: ForegroundActivity | None = None,
        session_started_at: datetime | None = None,
        dream_runner: Callable[..., list[dict]] | None = None,
        person_profile: str = "",
        profile_revision: int = 0,
    ) -> None:
        persona = current_persona()
        self.session = session
        self.memory = memory
        self.relationship = relationship
        self.speaker = speaker
        self.worker = worker
        self.target_id = target_id
        self.owner_id = owner_id or persona.subject_id
        self.agent_name = agent_name or persona.name
        self.notice_rounds = notice_rounds
        self.ephemeral = ephemeral
        self.foreground = foreground or ForegroundActivity()
        self.session_started_at = session_started_at
        self.dream_runner = dream_runner
        # Stable Person Profile injected once into messages[0]. When present,
        # relationship context is only injected dynamically after a change.
        self.person_profile = person_profile
        self.profile_revision = profile_revision
        self._last_relationship_context: str | None = None
        if self.person_profile:
            self._last_relationship_context = self._current_relationship_context()

    @classmethod
    def open(cls, *, ephemeral: bool | None = None) -> "Companion":
        """Build the real stores, session, speaker and notice worker.

        ``ephemeral=None`` follows ``NACRE_MEMORY_WRITE``; a false value makes
        this a temporary session that reads but never writes long-term stores.
        """
        if ephemeral is None:
            ephemeral = ephemeral_session_enabled()
        persona = current_persona()
        now = datetime.now()
        started_at = now.astimezone(timezone.utc)
        period = period_for(now.hour)
        memory = _open_memory(read_only=ephemeral)
        relationship = _open_relationship(
            ensure_subjects=not ephemeral, read_only=ephemeral
        )

        previous = continuity.load(memory, with_whom=USER_SUBJECT_ID)
        profile, profile_text = _load_person_profile(
            persona.persons_dir,
            person_id=USER_SUBJECT_ID,
            relationship=relationship,
            owner_id=persona.subject_id,
            agent_name=persona.name,
        )
        session = Session(
            seed=build_opening_seed(
                load_persona(),
                now=now,
                period=period,
                previous_scene=previous.scene,
                previous_summary=previous.summary,
                person_profile=profile_text,
            ),
            # Continue from where the last session left off, so feel/notice start
            # with the same situation the opening prompt describes.
            scene_description=previous.scene or persona.scene,
            who=USER_SUBJECT_ID,
        )
        logger.info(
            "continuity | loaded scene=%s summary=%s",
            "yes" if previous.scene else "no",
            "yes" if previous.summary else "no",
        )
        logger.debug(
            "continuity | scene=%r summary=%r", previous.scene, previous.summary
        )
        logger.info(
            "session start | scene=%r who=%s",
            session.scene().description,
            USER_SUBJECT_ID,
        )

        foreground = ForegroundActivity()
        worker = NoticeWorker(
            make_notice_runner(
                session=session,
                memory=memory,
                relationship=relationship,
                target_id=USER_SUBJECT_ID,
                owner_id=persona.subject_id,
                agent_name=persona.name,
                ephemeral=ephemeral,
                max_workers=config.notice_max_workers(),
            ),
            max_workers=config.notice_max_workers(),
            foreground=foreground,
        )
        speaker = Speaker(
            playback=PlaybackWorker(
                Player, on_busy_change=foreground.set_playback_busy
            ),
            client=FishAudio(),
            on_generate_start=worker.generation_started,
            on_generate_end=worker.generation_finished,
        )
        companion = cls(
            session=session,
            memory=memory,
            relationship=relationship,
            speaker=speaker,
            worker=worker,
            owner_id=persona.subject_id,
            agent_name=persona.name,
            ephemeral=ephemeral,
            foreground=foreground,
            session_started_at=started_at,
            dream_runner=_run_session_dream,
            person_profile=profile_text,
            profile_revision=profile.revision if profile is not None else 0,
        )
        _warmup_chat_model()
        worker.start()
        return companion

    def opening(self) -> None:
        """Speak the first line of the session."""
        print(f"{self.agent_name}:", flush=True)
        self.foreground.interaction_started()
        try:
            messages = self.session.messages
            if not self.person_profile:
                messages = _with_relationship_context(
                    self.relationship,
                    messages,
                    target_id=self.target_id,
                    owner_id=self.owner_id,
                    agent_name=self.agent_name,
                )
            reply = self.speaker.speak(messages, self.session.scene().description)
            self.session.add_assistant(reply)
        finally:
            self.foreground.interaction_finished()

    def turn(self, user_input: str) -> None:
        """Build the prompt for one turn, speak the reply, and persist it."""
        now = datetime.now()
        turn_id = self.session.turns + 1
        logger.debug(
            "turn %d | time=%s user=%r",
            turn_id,
            now.strftime("%H:%M"),
            user_input,
        )
        self.foreground.user_message()
        self.foreground.interaction_started()
        try:
            self.session.trim()
            # Snapshot prior turns before appending this one: they are context
            # for the notice stage only, never a new extraction target.
            history = self.session.context(rounds=max(self.notice_rounds - 1, 0))
            self.session.add_user(user_input)

            # First real input is the meaningful direct interaction (§8.1).
            if self.relationship is not None and not self.ephemeral:
                try:
                    ensure_record_after_interaction(
                        self.relationship,
                        owner_id=self.owner_id,
                        target_id=self.target_id,
                    )
                except Exception:  # record creation is best-effort
                    logger.debug("relationship record creation failed", exc_info=True)

            print(f"{self.agent_name}:", flush=True)
            messages = _prompt_with_recall(
                self.memory,
                self.session.messages,
                user_input,
                with_whom=self.target_id,
            )
            if self.person_profile:
                messages = self._with_relationship_delta(messages)
            else:
                messages = _with_relationship_context(
                    self.relationship,
                    messages,
                    target_id=self.target_id,
                    owner_id=self.owner_id,
                    agent_name=self.agent_name,
                )
            prompt = inject_current_time(
                messages,
                now=now,
                period=period_for(now.hour),
            )
            logger.debug("prompt | messages=%d", len(prompt))
            reply = self.speaker.speak(prompt, self.session.scene().description)
            self.session.add_assistant(reply)
            logger.debug("reply | %s", reply)

            # Queue this turn for the background notice worker (non-blocking).
            # ``new_turn`` is the exact user message + reply added this turn.
            new_turn: list[dict[str, str]] = [{"role": "user", "content": user_input}]
            if reply.strip():
                new_turn.append({"role": "assistant", "content": reply})
            self.worker.submit(
                new_turn,
                history=history,
                session_id=self.session.session_id,
                turn_id=turn_id,
                with_whom=self.session.scene().who,
            )
        finally:
            self.foreground.interaction_finished()

    def close(self) -> None:
        """Tear down in order: playback, notice drain, boundary, continuity."""
        self.speaker.close()
        # Drain pending notices first so scene/relationship are current for the
        # session-boundary review below.
        self.worker.stop()
        logger.info(
            "session end | turns=%d scene=%r",
            self.session.turns,
            self.session.scene().description,
        )
        # One dormancy/wake review at the session boundary (§8.2); never per message.
        if self.relationship is not None and not self.ephemeral:
            try:
                run_session_boundary(
                    self.relationship,
                    [self.target_id],
                    owner_id=self.owner_id,
                    interacted=True,
                )
            except Exception:  # boundary review is best-effort
                logger.debug("relationship session boundary failed", exc_info=True)
        # Remember how this session ended for the next opening.
        if not self.ephemeral:
            continuity.save(self.memory, self.session, with_whom=self.target_id)

    def dream(self) -> list[dict]:
        """Run session-end dreaming over facts written since this session began.

        Best-effort: failures are logged and never break shutdown. Ephemeral
        sessions never write memory, so they skip this step entirely. One model
        instance is built per run and reused for every action and batch.
        """
        started = time.perf_counter()
        at = datetime.now().isoformat(timespec="milliseconds")
        if self.ephemeral:
            logger.info("dream | session_end | skip | at=%s ephemeral session", at)
            return []
        if self.dream_runner is None:
            logger.debug(
                "dream | session_end | skip | at=%s dream runner not configured", at
            )
            return []
        if self.memory is None or not hasattr(self.memory, "path"):
            logger.info("dream | session_end | skip | at=%s memory unavailable", at)
            return []
        since = self.session_started_at
        logger.info(
            "dream | session_end | request | at=%s session=%s turns=%d since=%s",
            at,
            getattr(self.session, "session_id", ""),
            self.session.turns,
            since.isoformat() if since is not None else "all",
        )
        try:
            reports = self.dream_runner(self.memory.path, since=since)
        except Exception:
            logger.warning(
                "dream | session_end | failed | at=%s elapsed=%.3fs",
                datetime.now().isoformat(timespec="milliseconds"),
                time.perf_counter() - started,
                exc_info=True,
            )
            return []
        logger.info(
            "dream | session_end | complete | at=%s reports=%d elapsed=%.3fs",
            datetime.now().isoformat(timespec="milliseconds"),
            len(reports or ()),
            time.perf_counter() - started,
        )
        self._refresh_person_profile()
        return list(reports or ())

    def _current_relationship_context(self) -> str | None:
        if self.relationship is None:
            return None
        try:
            return relationship_context(
                self.relationship,
                target_id=self.target_id,
                owner_id=self.owner_id,
                agent_name=self.agent_name,
            )
        except Exception:
            logger.debug("relationship context render failed", exc_info=True)
            return None

    def _with_relationship_delta(self, messages: list[dict]) -> list[dict]:
        """Inject relationship context only when its rendered state changed."""
        current = self._current_relationship_context()
        if current is None:
            return messages
        if self._last_relationship_context is None:
            self._last_relationship_context = current
            return messages
        if current == self._last_relationship_context:
            return messages
        self._last_relationship_context = current
        return inject_relationship_context(
            messages, current, agent_name=self.agent_name
        )

    def _refresh_person_profile(self) -> None:
        """Refresh the in-memory profile snapshot after Dreaming."""
        if not self.person_profile:
            return
        try:
            store = PersonProfileStore(current_persona().persons_dir, read_only=True)
            profile = store.load(self.target_id)
        except Exception:
            logger.debug("person profile refresh failed", exc_info=True)
            return
        if profile is None or profile.revision <= self.profile_revision:
            return
        profile_text = render_person_profile(
            profile,
            self.relationship.get_record(self.target_id, self.owner_id)
            if self.relationship is not None
            else None,
            agent_name=self.agent_name,
        )
        logger.info(
            "person profile | refreshed | person=%s revision=%d->%d",
            self.target_id,
            self.profile_revision,
            profile.revision,
        )
        self.profile_revision = profile.revision
        self.person_profile = profile_text
