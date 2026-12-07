import logging

from brain.language.language import stream_sentences
from brain.language.llm import stream_tokens
from brain.system_one.feel import analyze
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

session = Session(
    "You are Ani, a cute goth girl. Reply in short first-person sentences."
    "\n\nUser: hey, how was your day?"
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
        update_state()
        # first decide which states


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
        for sentence in stream_sentences(stream_tokens(messages)):
            feeling = analyze(scene=SCENE, utterance=sentence)
            tag_formatting(feeling=feeling, text=sentence)
    finally:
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
