"""A conversation session: owns the running message history and its invariants.

``session`` is the single owner of "what the user said and what the persona said"
(see ``SESSION.md``). It keeps **two** views of the same conversation:

- ``messages`` — the LLM context window. Grows append-only between trims and is
  batch-trimmed at a high-water mark (``session.history``). This is what
  ``nacremancer/runtime/companion.py`` feeds to the model; its shape is cache-sensitive (see
  ``docs/KnownPitfalls/prefix-cache-and-window.md``).
- ``transcript`` — the full append-only record of every turn (seed included).
  Never trimmed, so memory extraction and the relationship extractor can read
  the whole conversation. Released wholesale with :meth:`Session.reset` at a
  session boundary instead of living until process exit.

Splitting them means the window can stay small (cheap prompts) while the record
survives, and the record can be released without disturbing prompt shape.

Memory summarization reads from a session; sessions never depend on memory, so
the data flows ``session -> memory``.
"""

import threading
import uuid
from datetime import datetime

from nacremancer.session.history import append_user, maybe_trim_history
from nacremancer.session.scene import SceneContext

MAX_HISTORY_MESSAGES = 12  # 约 6 轮对话
HIGH_WATER_MESSAGES = MAX_HISTORY_MESSAGES + 6


class Session:
    """Holds the message lists plus the append/trim rules that keep them valid.

    ``messages[0]`` is the persona/user seed and is preserved untouched by
    trimming. Empty assistant replies are not appended, and consecutive user
    turns are merged, so role alternation holds at every point. Both the
    window (``messages``) and the full record (``transcript``) receive every
    turn; only the window is ever trimmed.
    """

    def __init__(
        self,
        seed: str | None = None,
        *,
        scene_description: str = "",
        who: str | None = None,
        clock=datetime.now,
        max_messages: int = MAX_HISTORY_MESSAGES,
        high_water: int = HIGH_WATER_MESSAGES,
        session_id: str | None = None,
    ) -> None:
        # The companion cycle runs notice in a background worker that writes the
        # scene while the main thread appends turns; guard the shared state.
        self._lock = threading.RLock()
        self.session_id = session_id or uuid.uuid4().hex
        self.messages: list[dict] = []
        self._transcript: list[dict] = []
        if seed:
            self.messages.append({"role": "user", "content": seed})
            self._transcript.append({"role": "user", "content": seed})
        self._scene_description = scene_description
        self._who = who
        self._clock = clock
        self._max = max_messages
        self._high_water = high_water

    # -- reads -------------------------------------------------------------

    @property
    def seed(self) -> dict:
        return self.messages[0]

    @property
    def turns(self) -> int:
        """Completed user turns in the full record (does not shrink on trim)."""
        with self._lock:
            return sum(1 for m in self._transcript[1:] if m["role"] == "user")

    @property
    def transcript(self) -> list[dict]:
        """The full append-only record, seed included. A copy: callers must not
        mutate it. Never trimmed; use :meth:`reset` to release it."""
        with self._lock:
            return list(self._transcript)

    def scene(self) -> SceneContext:
        """Objective snapshot for System One's ``feel.analyze``.

        Only facts about the situation (description, wall-clock time, how many
        exchanges have happened). No emotion, no persona, no history window.
        ``turns`` counts every user input in the full record, so it does not
        shrink when the window trims.
        """
        with self._lock:
            turns = sum(1 for m in self._transcript[1:] if m["role"] == "user")
            description = self._scene_description
            who = self._who
        return SceneContext(
            description=description,
            who=who,
            context={"time": self._clock().isoformat(), "turns": turns},
        )

    def context(self, rounds: int = 3) -> list[dict]:
        """Last ``rounds`` user/assistant exchanges as a read-only slice.

        This is the display / memory / scene view from ``SESSION.md`` — **not**
        the LLM prompt. The prompt is ``messages`` (the growing, cache-safe
        window). Reads from the full transcript so it is not bounded by trim.
        """
        if rounds <= 0:
            return []
        with self._lock:
            tail = self._transcript[1:]
        return tail[-(rounds * 2) :]

    # -- writes ------------------------------------------------------------

    def add_user(self, text: str) -> None:
        with self._lock:
            append_user(self.messages, text)
            append_user(self._transcript, text)

    def add_assistant(self, reply: str) -> None:
        # 空回复不能入历史：会让角色交替断裂（user,user / 空 assistant），
        # 直接导致下一轮 400 或模型"像新会话"。
        if not reply.strip():
            return
        message = {"role": "assistant", "content": reply}
        with self._lock:
            self.messages.append(message)
            self._transcript.append(dict(message))

    def trim(self) -> None:
        """Trim the LLM window only. Exceeds the high-water mark, batch-trims
        back to the low-water size. The transcript is untouched."""
        with self._lock:
            self.messages = maybe_trim_history(
                self.messages, self._max, self._high_water
            )

    def update_scene(
        self, *, description: str | None = None, who: str | None = None
    ) -> None:
        """Write interface for the current scene snapshot.

        The notice stage's ``SessionState`` calls this after a gate decision,
        passing only the fields that changed. This is the single sanctioned way
        to mutate the scene; callers never touch the description/who directly.
        """
        with self._lock:
            if description is not None:
                self._scene_description = description
            if who is not None:
                self._who = who

    def reset(self) -> None:
        """Drop the whole conversation (window **and** full record).

        This is the hook that lets history be released at a session boundary
        instead of living until process exit. Callers that keep talking should
        re-seed (construct a new ``Session`` or ``add_user`` again).
        """
        with self._lock:
            self.messages.clear()
            self._transcript.clear()
