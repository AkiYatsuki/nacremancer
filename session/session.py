"""A conversation session: owns the running message history and its invariants.

``session`` is the single owner of "what the user said and what Ani said"
(see ``SESSION.md``). It wraps the pure helpers in ``session.history`` with the
state a conversation actually needs, so callers (chat loop, memory summarizer)
read and grow one object instead of juggling a bare ``messages`` list.

Memory summarization reads from a session; sessions never depend on memory, so
the data flows ``session -> memory``.
"""

from datetime import datetime

from session.history import append_user, maybe_trim_history
from session.scene import SceneContext

MAX_HISTORY_MESSAGES = 12  # 约 6 轮对话
HIGH_WATER_MESSAGES = MAX_HISTORY_MESSAGES + 6


class Session:
    """Holds the message list plus the append/trim rules that keep it valid.

    ``messages[0]`` is the persona/user seed and is preserved untouched by
    trimming. Empty assistant replies are not appended, and consecutive user
    turns are merged, so role alternation holds at every point.
    """

    def __init__(
        self,
        seed: str | None = None,
        *,
        scene_description: str = "",
        clock=datetime.now,
        max_messages: int = MAX_HISTORY_MESSAGES,
        high_water: int = HIGH_WATER_MESSAGES,
    ) -> None:
        self.messages: list[dict] = []
        if seed:
            self.messages.append({"role": "user", "content": seed})
        self._scene_description = scene_description
        self._clock = clock
        self._max = max_messages
        self._high_water = high_water

    # -- reads -------------------------------------------------------------

    @property
    def seed(self) -> dict:
        return self.messages[0]

    def scene(self) -> SceneContext:
        """Objective snapshot for System One's ``feel.analyze``.

        Only facts about the situation (description, wall-clock time, how many
        exchanges have happened). No emotion, no persona, no history window.
        """
        turns = sum(1 for m in self.messages[1:] if m["role"] == "user")
        return SceneContext(
            description=self._scene_description,
            context={"time": self._clock().isoformat(), "turns": turns},
        )

    def context(self, rounds: int = 3) -> list[dict]:
        """Last ``rounds`` user/assistant exchanges, seed excluded.

        A round is a user turn plus the assistant reply that follows it.
        """
        tail = self.messages[1:]
        return tail[-(rounds * 2) :]

    # -- writes ------------------------------------------------------------

    def add_user(self, text: str) -> None:
        append_user(self.messages, text)

    def add_assistant(self, reply: str) -> None:
        # 空回复不能入历史：会让角色交替断裂（user,user / 空 assistant），
        # 直接导致下一轮 400 或模型"像新会话"。
        if reply.strip():
            self.messages.append({"role": "assistant", "content": reply})

    def trim(self) -> None:
        """Exceed the high-water mark, batch-trim back to the low-water size."""
        self.messages = maybe_trim_history(self.messages, self._max, self._high_water)
