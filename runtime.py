"""Companion loop: respond -> speak -> notice (state update).

``companion_loop`` is the runtime shape; ``chat.py`` remains the live entrypoint.
Each turn generates and speaks a reply, then ``notice`` decides which state
(memory / session / relationship) to update.

See ``docs/KnownPitfalls/prefix-cache-and-window.md`` before changing it.
"""

import logging
import sys

from brain.language.language import stream_sentences
from brain.language.llm import stream_tokens
from brain.memory import Memory
from brain.system_one.feel import analyze
from brain.system_one.notice import Context, notice
from debug_log import configure as configure_debug
from relationship import Relationship
from relationship.render import (
    ensure_identity,
    ensure_record_after_interaction,
    inject_relationship_context,
    relationship_context,
    run_session_boundary,
)
from session.session import Session
from voice.fish_audio.tag_formatting import tag_formatting

SCENE = "Ani, a 22-year-old goth woman, talking with the user late at night."

# How many recent exchanges the notice stage reads. Short lines ("he just left",
# "your turn") only make sense against the turns they refer back to.
NOTICE_ROUNDS = 3

# Fixed name so a direct ``python runtime.py`` run logs as "runtime", not
# "__main__" (which is what ``__name__`` resolves to for an entrypoint).
logger = logging.getLogger("runtime")

OWNER_SUBJECT_ID = "subj_ani"
USER_SUBJECT_ID = "subj_user"

# Relationship storage is best-effort: the demo still runs if the DB is
# unavailable. This integration never uses MCP or model-side tool calls (§12).
try:
    relationship = Relationship()
except Exception:  # relationship is best-effort
    logger.debug("relationship store unavailable; continuing without it", exc_info=True)
    relationship = None

# Memory is best-effort too: the loop keeps running without a store, but the
# notice stage will skip the memory write instead of failing.
try:
    memory = Memory()
except Exception:
    logger.debug("memory store unavailable; notice will skip memory", exc_info=True)
    memory = None

session = Session(
    "You are Ani, a cute goth girl. Reply in short first-person sentences."
    "\n\nUser: hey, how was your day?",
    scene_description=SCENE,
    who=USER_SUBJECT_ID,
)


def _turns() -> int:
    """Completed user turns, read safely from the scene snapshot."""
    return int((session.scene().context or {}).get("turns", 0))


def _previous_state() -> dict[str, str]:
    """Last known state the notice stage compares this turn against."""
    previous: dict[str, str] = {}
    if relationship is None:
        return previous
    try:
        previous["relationship"] = relationship_context(
            relationship,
            target_id=USER_SUBJECT_ID,
            owner_id=OWNER_SUBJECT_ID,
        )
    except Exception:  # context render is best-effort
        logger.debug("relationship context unavailable for notice", exc_info=True)
    return previous


def _notice_context() -> Context:
    previous = _previous_state()
    previous["scene"] = session.scene().description
    context = Context.from_session(session, rounds=NOTICE_ROUNDS, previous=previous)
    logger.debug(
        "context | turns=%d history=%d previous=%s",
        _turns(),
        len(context.history),
        sorted(context.previous),
    )
    return context


def _with_relationship_context(messages: list[dict]) -> list[dict]:
    """Attach the current relationship state as a non-authoritative instruction."""
    if relationship is None:
        return messages
    try:
        return inject_relationship_context(
            messages,
            relationship_context(
                relationship,
                target_id=USER_SUBJECT_ID,
                owner_id=OWNER_SUBJECT_ID,
            ),
        )
    except Exception:  # context injection is best-effort
        logger.debug("relationship context injection failed", exc_info=True)
        return messages


def speak(sentence: str) -> None:
    """Tag one sentence with Ani's feeling and hand it to the audio service."""
    feeling = analyze(scene=SCENE, utterance=sentence)
    logger.debug(
        "feel | emotions=%s delivery=%s | %s",
        feeling.emotions,
        feeling.delivery,
        sentence.strip(),
    )
    tag_formatting(feeling=feeling, text=sentence)


def respond() -> bool:
    """Read one user turn, speak Ani's reply, and persist it.

    Returns ``False`` when input is closed so the companion loop can stop.
    """
    try:
        user_input = input("You: ")
    except EOFError:
        return False

    session.trim()
    session.add_user(user_input)

    # First real input is the meaningful direct interaction (§8.1).
    if relationship is not None:
        try:
            ensure_identity(
                relationship,
                owner_id=OWNER_SUBJECT_ID,
                target_id=USER_SUBJECT_ID,
            )
            ensure_record_after_interaction(
                relationship,
                owner_id=OWNER_SUBJECT_ID,
                target_id=USER_SUBJECT_ID,
            )
        except Exception:  # record setup is best-effort
            logger.debug("relationship record setup failed", exc_info=True)

    print("Ani:", flush=True)
    messages = _with_relationship_context(session.messages)
    logger.debug(
        "turn %d | user=%r | prompt_messages=%d",
        _turns(),
        user_input,
        len(messages),
    )
    reply_parts: list[str] = []
    for index, sentence in enumerate(stream_sentences(stream_tokens(messages)), 1):
        logger.debug("sentence %d | %s", index, sentence.strip())
        reply_parts.append(sentence)
        speak(sentence)
    reply = "".join(reply_parts)
    session.add_assistant(reply)
    logger.debug("reply | %s", reply.strip())
    return True


def companion_loop() -> None:
    """Respond, speak, then let notice decide which states to update.

    ``notice`` fuses decide+write for session/relationship and shares one score
    call for memory, so a single pass per reply is all the loop needs.
    """
    while respond():
        logger.debug("notice | start")
        try:
            notice(
                _notice_context(),
                memory=memory,
                session=session,
                relationship=relationship,
                target_id=USER_SUBJECT_ID,
                owner_id=OWNER_SUBJECT_ID,
            )
        except Exception:  # notice is best-effort; never break the loop
            logger.debug("notice stage failed", exc_info=True)
        else:
            logger.debug("notice | done | scene=%r", session.scene().description)


def main() -> None:
    """Create the relationship identity once, run the loop, review at exit."""
    log_path = configure_debug()
    if log_path is not None:
        # stderr, not stdout: the conversation stream stays clean.
        print(f"[debug] trace -> {log_path}", file=sys.stderr, flush=True)
    logger.info(
        "session start | scene=%r who=%s owner=%s",
        SCENE,
        USER_SUBJECT_ID,
        OWNER_SUBJECT_ID,
    )

    if relationship is not None:
        try:
            ensure_identity(
                relationship,
                owner_id=OWNER_SUBJECT_ID,
                target_id=USER_SUBJECT_ID,
            )
        except Exception:  # subject setup is best-effort
            logger.debug("relationship identity setup failed", exc_info=True)

    try:
        companion_loop()
    except KeyboardInterrupt:
        pass
    finally:
        logger.info(
            "session end | turns=%d scene=%r",
            _turns(),
            session.scene().description,
        )
        # One dormancy/wake review at the session boundary (§8.2); never per message.
        if relationship is not None:
            try:
                run_session_boundary(
                    relationship,
                    [USER_SUBJECT_ID],
                    owner_id=OWNER_SUBJECT_ID,
                    interacted=True,
                )
            except Exception:  # boundary review is best-effort
                logger.debug("relationship session boundary failed", exc_info=True)


if __name__ == "__main__":
    main()
