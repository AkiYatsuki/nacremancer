"""Companion: composition root, one-turn orchestration and lifecycle.

One turn flows ``trim -> add_user -> record -> prompt -> speak -> add_assistant
-> notice.submit``. :meth:`Companion.open` builds the stores, session, speaker
and notice worker; :meth:`Companion.close` releases them in the order that
keeps the last turn persisted before the session boundary is reviewed.

This module is an action (imperative shell): business rules live in
``voice.reply``, ``brain.system_one.notice``, ``session`` and
``relationship``; nothing below this layer imports it.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from datetime import datetime

import ollama
from fishaudio import FishAudio

from brain. import Memory
from brain..context import inject_recall
from brain..dreaming import ExperienceQueue
from brain..dreaming.scheduler import DreamingScheduler, ForegroundActivity
from brain.system_one.notice import Context, notice
from brain.system_one.notice_worker import (
    NOTICE_MAX_WORKERS,
    NoticeJob,
    NoticeWorker,
)
from config.models import LLM as CHAT_MODEL
from relationship import Relationship
from relationship.render import (
    ensure_identity,
    ensure_record_after_interaction,
    inject_relationship_context,
    relationship_context,
    run_session_boundary,
)
from runtime.relationship_delivery import relationship_context_for
from session import continuity
from session.opening import build_opening_seed, inject_current_time, load_persona
from session.session import Session
from voice.api.stream import Player
from voice.playback import PlaybackWorker
from voice.reply import Speaker

logger = logging.getLogger(__name__)


SCENE = "You are Ani, a 22-year-old goth woman, talking with the user"


_FALSE = {"0", "false", "no", "off"}


def ephemeral_session_enabled() -> bool:
    """Whether this is a temporary session (``ANI_MEMORY_WRITE=0``).

    Unset/blank or truthy defaults to a persistent session. A false value
    (``0``/``false``/``no``/``off``, e.g. from ``--env-file .env``) treats
    the session as temporary: it still reads long-term memory/relationship
    context, but writes neither memory, relationship, nor session continuity.
    """
    raw = os.environ.get("ANI_MEMORY_WRITE", "").strip().lower()
    return raw in _FALSE


# How many recent exchanges the notice stage reads. Short lines ("he just left",
# "your turn") only make sense against the turns they refer back to.
NOTICE_ROUNDS = 3

OWNER_SUBJECT_ID = "subj_ani"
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
                    f"{entry.topic or 'untitled'}: {entry.content[:60]!r}"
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
    owner_id: str = OWNER_SUBJECT_ID,
) -> list[dict]:
    """Attach the current relationship state as a non-authoritative instruction."""
    if relationship is None:
        return messages
    try:
        return inject_relationship_context(
            messages,
            relationship_context(
                relationship,
                target_id=target_id,
                owner_id=owner_id,
            ),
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
    owner_id: str = OWNER_SUBJECT_ID,
) -> Context:
    """Worker-side context: frozen turns plus the current scene / relationship.

    Reading the live scene and relationship (rather than a snapshot taken at
    enqueue time) makes each notice see the previous notice's writes, which is
    what "what changed this turn" is supposed to compare against.
    """
    scene = session.scene()
    previous: dict[str, str] = {"scene": scene.description}
    if relationship is not None:
        try:
            previous["relationship"] = relationship_context(
                relationship,
                target_id=target_id,
                owner_id=owner_id,
            )
        except Exception:  # context render is best-effort
            logger.debug("relationship context unavailable for notice", exc_info=True)
    return Context.from_turns(
        job.history,
        scene=scene.description,
        with_whom=scene.who,
        previous=previous,
    )


def _open_experience_queue(memory):
    if memory is None:
        return None
    try:
        return ExperienceQueue(memory)
    except Exception:
        logger.debug("experience queue unavailable", exc_info=True)
        return None


def make_notice_runner(
    *,
    session: Session,
    memory,
    relationship,
    target_id: str = USER_SUBJECT_ID,
    owner_id: str = OWNER_SUBJECT_ID,
    ephemeral: bool = False,
    experience_queue=None,
    max_workers: int = NOTICE_MAX_WORKERS,
    notice_fn=notice,
) -> Callable[[NoticeJob, Callable[[], None]], None]:
    """Build the ``run(job, before_lane)`` callback for :class:`NoticeWorker`.

    In ephemeral mode the context still renders the current relationship, but
    ``notice`` receives neither store, so no long-term state is written.
    """

    def run(job: NoticeJob, before_lane: Callable[[], None]) -> None:
        kwargs = {}
        if experience_queue is not None and not ephemeral:
            kwargs["experience_queue"] = experience_queue
        notice_fn(
            build_notice_context(
                job,
                session=session,
                relationship=relationship,
                target_id=target_id,
                owner_id=owner_id,
            ),
            memory=None if ephemeral else memory,
            session=session,
            relationship=None if ephemeral else relationship,
            target_id=target_id,
            owner_id=owner_id,
            max_workers=max_workers,
            before_lane=before_lane,
            **kwargs,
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
            owner_id=OWNER_SUBJECT_ID,
            target_id=USER_SUBJECT_ID,
            platform=USER_CHANNEL_ALIAS,
            external_id=USER_SUBJECT_ID,
        )
    except Exception:  # subject setup is best-effort
        logger.debug("relationship subject setup failed", exc_info=True)
    return relationship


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
        owner_id: str = OWNER_SUBJECT_ID,
        notice_rounds: int = NOTICE_ROUNDS,
        ephemeral: bool = False,
        foreground: ForegroundActivity | None = None,
        scheduler: DreamingScheduler | None = None,
        experience_queue=None,
    ) -> None:
        self.session = session
        self.memory = memory
        self.relationship = relationship
        self.speaker = speaker
        self.worker = worker
        self.target_id = target_id
        self.owner_id = owner_id
        self.notice_rounds = notice_rounds
        self.ephemeral = ephemeral
        self.foreground = foreground or ForegroundActivity()
        # Ephemeral sessions must never start background dreaming.
        self.scheduler = None if ephemeral else scheduler
        self.experience_queue = experience_queue

    @classmethod
    def open(cls, *, ephemeral: bool | None = None) -> "Companion":
        """Build the real stores, session, speaker and notice worker.

        ``ephemeral=None`` follows ``ANI_MEMORY_WRITE``; a false value makes
        this a temporary session that reads but never writes long-term stores.
        """
        if ephemeral is None:
            ephemeral = ephemeral_session_enabled()
        now = datetime.now()
        period = period_for(now.hour)
        memory = _open_memory(read_only=ephemeral)
        relationship = _open_relationship(
            ensure_subjects=not ephemeral, read_only=ephemeral
        )

        previous = continuity.load(memory, with_whom=USER_SUBJECT_ID)
        session = Session(
            seed=build_opening_seed(
                load_persona(),
                now=now,
                period=period,
                previous_scene=previous.scene,
                previous_summary=previous.summary,
            ),
            # Continue from where the last session left off, so feel/notice start
            # with the same situation the opening prompt describes.
            scene_description=previous.scene or SCENE,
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

        experience_queue = None if ephemeral else _open_experience_queue(memory)
        foreground = ForegroundActivity()
        worker = NoticeWorker(
            make_notice_runner(
                session=session,
                memory=memory,
                relationship=relationship,
                target_id=USER_SUBJECT_ID,
                owner_id=OWNER_SUBJECT_ID,
                ephemeral=ephemeral,
                experience_queue=experience_queue,
                max_workers=NOTICE_MAX_WORKERS,
            ),
            max_workers=NOTICE_MAX_WORKERS,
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
        scheduler = None
        if not ephemeral and experience_queue is not None:
            scheduler = DreamingScheduler(
                memory,
                queue=experience_queue,
                foreground=foreground,
                relationship_context_provider=(
                    None
                    if relationship is None
                    else lambda: relationship_context_for(
                        relationship,
                        target_subject_id=USER_SUBJECT_ID,
                        owner_id=OWNER_SUBJECT_ID,
                    )
                ),
            )
        companion = cls(
            session=session,
            memory=memory,
            relationship=relationship,
            speaker=speaker,
            worker=worker,
            ephemeral=ephemeral,
            foreground=foreground,
            scheduler=scheduler,
            experience_queue=experience_queue,
        )
        _warmup_chat_model()
        worker.start()
        if scheduler is not None:
            scheduler.start()
        return companion

    def opening(self) -> None:
        """Speak the first line of the session."""
        print("Ani:", flush=True)
        self.foreground.interaction_started()
        try:
            prompt = _with_relationship_context(
                self.relationship,
                self.session.messages,
                target_id=self.target_id,
                owner_id=self.owner_id,
            )
            reply = self.speaker.speak(prompt, self.session.scene().description)
            self.session.add_assistant(reply)
        finally:
            self.foreground.interaction_finished()

    def turn(self, user_input: str) -> None:
        """Build the prompt for one turn, speak the reply, and persist it."""
        now = datetime.now()
        logger.debug(
            "turn %d | time=%s user=%r",
            self.session.turns + 1,
            now.strftime("%H:%M"),
            user_input,
        )
        self.foreground.user_message()
        self.foreground.interaction_started()
        try:
            self.session.trim()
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

            print("Ani:", flush=True)
            prompt = inject_current_time(
                _with_relationship_context(
                    self.relationship,
                    _prompt_with_recall(
                        self.memory,
                        self.session.messages,
                        user_input,
                        with_whom=self.target_id,
                    ),
                    target_id=self.target_id,
                    owner_id=self.owner_id,
                ),
                now=now,
                period=period_for(now.hour),
            )
            logger.debug("prompt | messages=%d", len(prompt))
            reply = self.speaker.speak(prompt, self.session.scene().description)
            self.session.add_assistant(reply)
            logger.debug("reply | %s", reply)

            # Queue this turn for the background notice worker (non-blocking).
            self.worker.submit(self.session.context(rounds=self.notice_rounds))
        finally:
            self.foreground.interaction_finished()

    def close(self) -> None:
        """Tear down in order: playback, notice drain, boundary, continuity."""
        if self.scheduler is not None:
            self.scheduler.stop()
        self.speaker.close()
        # Drain pending notices first so scene/relationship are current for the
        # session-boundary review below.
        self.worker.stop()
        if self.experience_queue is not None:
            try:
                self.experience_queue.close()
            except Exception:
                logger.debug("experience queue close failed", exc_info=True)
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
