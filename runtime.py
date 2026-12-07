"""Scaffold: the target companion-loop shape, NOT a runnable entrypoint.

This module is an unfinished sketch (``companion_loop`` calls ``respond`` /
``speak`` which are not defined here) and is not imported by anything. The live
entrypoint is ``chat.py``. Keep this file as a design reference for the future
runtime; do not treat it as the program to run.

See ``docs/KnownPitfalls/prefix-cache-and-window.md`` before changing it.
"""

import logging

from brain.language.language import stream_sentences
from brain.language.llm import stream_tokens
from brain.memory import Memory
from brain.system_one.feel import analyze
from brain.system_one.notice import Context, notice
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

logger = logging.getLogger(__name__)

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


def _dialogue_snapshot() -> dict[str, str]:
    """Most recent user and Ani turn, as speaker -> text, the shape notice expects."""
    dialogue: dict[str, str] = {}
    for message in reversed(session.messages):
        role = message.get("role")
        if role == "user":
            speaker = "User"
        elif role == "assistant":
            speaker = "Ani"
        else:
            continue
        content = str(message.get("content", "")).strip()
        if content and speaker not in dialogue:
            dialogue[speaker] = content
        if "User" in dialogue and "Ani" in dialogue:
            break

    ordered: dict[str, str] = {}
    if "User" in dialogue:
        ordered["User"] = dialogue["User"]
    if "Ani" in dialogue:
        ordered["Ani"] = dialogue["Ani"]
    return ordered


def _notice_context() -> Context:
    scene = session.scene()
    return Context(
        scene=scene.description,
        dialogue=_dialogue_snapshot(),
        with_whom=scene.who,
    )


def companion_loop():
    """
    1. Generate Response to the prompt
    2. Launch the audio playing service in BG(and cut the already playing sound last round)
    3. LLM decides if she should record something into her memory.
    """
    while True:
        # Respond to the user
        respond()
        # AUdio playing in background, [TODO] refactor /voice/api/stream.py
        speak()
        # state Update, system 1 decides if it should update states and which(by choice, but can it run multiple choices?)
        # session update, or relationship update, or memory update. usually memory update comes together with relationship update. Must be some important event.
        try:
            notice(_notice_context(), memory=memory, session=session)
        except Exception:  # notice is best-effort; never break the loop
            logger.debug("notice stage failed", exc_info=True)


def main():
    messages = session.messages

    # The initial user message is a meaningful direct interaction (§8.1):
    # ensure identities, create the record once, and inject the rendered state.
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
            messages = inject_relationship_context(
                messages,
                relationship_context(
                    relationship,
                    target_id=USER_SUBJECT_ID,
                    owner_id=OWNER_SUBJECT_ID,
                ),
            )
        except Exception:  # context injection is best-effort
            logger.debug("relationship context injection failed", exc_info=True)
            messages = session.messages

    try:
        reply_parts: list[str] = []
        for sentence in stream_sentences(stream_tokens(messages)):
            reply_parts.append(sentence)
            feeling = analyze(scene=SCENE, utterance=sentence)
            tag_formatting(feeling=feeling, text=sentence)
    finally:
        # Persist the reply, then let the notice stage decide what (if anything)
        # is worth keeping. Per reply, not per message.
        session.add_assistant("".join(reply_parts))
        try:
            notice(_notice_context(), memory=memory, session=session)
        except Exception:  # notice is best-effort
            logger.debug("notice stage failed", exc_info=True)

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
