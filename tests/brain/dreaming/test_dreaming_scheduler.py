"""Tests for #55: strict-idle Dreaming scheduler and background worker."""

from __future__ import annotations

import sqlite3
import threading
from contextlib import contextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from brain.memory import Memory
from brain.memory.dreaming.queue import ExperienceQueue
from brain.memory.dreaming.scheduler import (
    SCHEDULED_FALLBACK_REASON,
    DreamingScheduler,
    ForegroundActivity,
)
from brain.system_one.notice_worker import NoticeWorker
from runtime.companion import Companion
from session.session import Session
from voice.playback import PlaybackWorker

FIXED_NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)


def _dt_clock():
    return FIXED_NOW


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Response:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


class _FakeChat:
    def __init__(self, *, on_call=None, content: str = '{"knowledge": []}') -> None:
        self.calls: list[dict] = []
        self.on_call = on_call
        self.content = content

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.on_call is not None:
            self.on_call(self, kwargs)
        return _Response(self.content)


@contextmanager
def _env(
    tmp_path,
    clock: _FakeClock,
    *,
    foreground: ForegroundActivity | None = None,
    chat: _FakeChat | None = None,
    **kwargs,
):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)
    queue = ExperienceQueue(memory, clock=_dt_clock)
    fg = foreground or ForegroundActivity(clock=clock)
    chat = chat or _FakeChat()
    options = {
        "queue": queue,
        "foreground": fg,
        "clock": clock,
        "idle_duration": 300.0,
        "scheduled_interval": 3600.0,
        "poll_interval": 0.005,
        "threshold_count": 2,
        "threshold_value": 10.0,
        "high_priority": 3.0,
        "chat_fn": chat,
        "timestamp_clock": _dt_clock,
    }
    options.update(kwargs)
    scheduler = DreamingScheduler(memory, **options)
    try:
        yield SimpleNamespace(
            path=path,
            memory=memory,
            queue=queue,
            scheduler=scheduler,
            foreground=fg,
            chat=chat,
            clock=clock,
        )
    finally:
        scheduler.stop()
        queue.close()
        memory.close()


def _enqueue_two(queue: ExperienceQueue):
    first = queue.enqueue("User likes jazz.", importance=1.0, source_id="s1")
    second = queue.enqueue("User plays piano.", importance=1.0, source_id="s2")
    return first, second


def _rows(path, sql: str) -> list[tuple]:
    with sqlite3.connect(path) as conn:
        return [tuple(row) for row in conn.execute(sql).fetchall()]


def _table_counts(path, tables: tuple[str, ...]) -> tuple[int, ...]:
    counts = []
    with sqlite3.connect(path) as conn:
        for table in tables:
            counts.append(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    return tuple(counts)


def test_threshold_request_waits_for_sustained_idle_window(tmp_path):
    clock = _FakeClock(1000.0)
    with _env(tmp_path, clock) as env:
        first, second = _enqueue_two(env.queue)

        assert env.scheduler.tick() is None
        request = env.scheduler.pending_request()
        assert request is not None
        assert request.reason == "threshold_count"
        assert request.event_count == 2
        assert env.chat.calls == []

        clock.advance(299.0)
        assert env.scheduler.tick() is None
        assert env.chat.calls == []

        clock.advance(1.0)
        result = env.scheduler.tick()
        assert result is not None
        assert result.status == "completed"
        # One consolidation call + one exploration call.
        assert len(env.chat.calls) == 2
        assert env.queue.checkpoint() == second.seq == first.seq + 1
        assert env.queue.pending() == []
        assert env.scheduler.pending_request() is None


@pytest.mark.parametrize(
    "signal",
    ["user_message", "generation", "playback", "interaction"],
)
def test_any_foreground_signal_postpones_pending_dream(tmp_path, signal):
    clock = _FakeClock(1000.0)
    with _env(tmp_path, clock) as env:
        _enqueue_two(env.queue)
        assert env.scheduler.tick() is None
        request = env.scheduler.pending_request()
        assert request is not None

        clock.advance(299.0)
        if signal == "user_message":
            env.foreground.user_message()
        elif signal == "generation":
            env.foreground.generation_started()
        elif signal == "playback":
            env.foreground.playback_started()
        else:
            env.foreground.interaction_started()

        # The original idle deadline passed, but the request is postponed.
        clock.advance(1.0)
        assert env.scheduler.tick() is None
        assert env.chat.calls == []
        assert env.scheduler.pending_request().id == request.id

        if signal == "user_message":
            # Idle window restarts at the message timestamp (t=1299).
            clock.advance(299.0)
        else:
            assert env.foreground.busy
            finish = {
                "generation": env.foreground.generation_finished,
                "playback": env.foreground.playback_finished,
                "interaction": env.foreground.interaction_finished,
            }[signal]
            finish()
            assert not env.foreground.busy
            # Idle starts when the foreground activity ends (t=1300).
            clock.advance(299.0)
            assert env.scheduler.tick() is None
            assert env.chat.calls == []
            clock.advance(1.0)

        result = env.scheduler.tick()
        assert result is not None
        assert len(env.chat.calls) == 2
        assert env.scheduler.pending_request() is None


def test_scheduled_fallback_produces_request_below_threshold(tmp_path):
    clock = _FakeClock(1000.0)
    with _env(tmp_path, clock, scheduled_interval=3600.0) as env:
        event = env.queue.enqueue("small event", importance=0.5, source_id="s1")

        # Even though idle is satisfied, no trigger has produced a request yet.
        clock.advance(300.0)
        assert env.scheduler.tick() is None
        assert env.scheduler.pending_request() is None
        assert env.chat.calls == []

        clock.advance(3300.0)  # scheduled fallback interval elapses
        result = env.scheduler.tick()
        assert result is not None
        assert len(env.chat.calls) == 2
        assert env.queue.checkpoint() == event.seq
        assert env.queue.pending() == []
        assert _rows(
            env.path,
            "SELECT reason, status FROM dream_requests",
        ) == [(SCHEDULED_FALLBACK_REASON, "fulfilled")]


def test_scheduled_fallback_cannot_bypass_idle_gate(tmp_path):
    clock = _FakeClock(1000.0)
    with _env(tmp_path, clock, scheduled_interval=3600.0) as env:
        event = env.queue.enqueue("small event", importance=0.5, source_id="s1")
        env.foreground.generation_started()

        clock.advance(3600.0)
        assert env.scheduler.tick() is None
        request = env.scheduler.pending_request()
        assert request is not None
        assert request.reason == SCHEDULED_FALLBACK_REASON
        assert request.event_count == 1
        assert env.chat.calls == []

        # Still busy much later: the pending request must keep waiting.
        clock.advance(1000.0)
        assert env.scheduler.tick() is None
        assert env.chat.calls == []

        env.foreground.generation_finished()  # t=5600
        clock.advance(299.0)
        assert env.scheduler.tick() is None
        assert env.chat.calls == []

        clock.advance(1.0)
        result = env.scheduler.tick()
        assert result is not None
        assert len(env.chat.calls) == 2
        assert env.queue.checkpoint() == event.seq


def test_event_arriving_during_run_stays_pending_for_next_snapshot(tmp_path):
    clock = _FakeClock(1000.0)
    late_holder: list = []

    def on_call(chat, kwargs):
        if len(chat.calls) == 1:
            late_holder.append(
                env.queue.enqueue("Event during run.", importance=3.0, source_id="s2")
            )

    chat = _FakeChat(on_call=on_call)
    with _env(tmp_path, clock, chat=chat) as env:
        first = env.queue.enqueue("First event.", importance=3.0, source_id="s1")
        clock.advance(300.0)

        first_result = env.scheduler.tick()
        assert first_result is not None
        late = late_holder[0]
        assert first_result.input_checkpoint == 0
        assert first_result.output_checkpoint == first.seq
        assert env.queue.checkpoint() == first.seq
        assert [event.id for event in env.queue.pending()] == [late.id]
        assert "First event." in env.chat.calls[0]["messages"][0]["content"]
        assert "Event during run." not in env.chat.calls[0]["messages"][0]["content"]

        # The next run takes a fresh snapshot containing only the late event.
        second_result = env.scheduler.tick()
        assert second_result is not None
        assert len(env.chat.calls) == 4
        second_prompt = env.chat.calls[2]["messages"][0]["content"]
        assert "Event during run." in second_prompt
        assert "First event." not in second_prompt
        assert env.queue.checkpoint() == late.seq
        assert env.queue.pending() == []


def test_background_worker_does_not_block_foreground_and_stops_cleanly(tmp_path):
    clock = _FakeClock(1000.0)
    started = threading.Event()
    release = threading.Event()

    def on_call(chat, kwargs):
        started.set()
        release.wait(2)

    chat = _FakeChat(on_call=on_call)
    with _env(tmp_path, clock, chat=chat) as env:
        env.queue.enqueue("event", importance=3.0, source_id="s1")
        clock.advance(300.0)
        env.scheduler.start()
        try:
            assert started.wait(2), "dreaming run never started"
            finished = threading.Event()

            def foreground_action():
                env.foreground.user_message()
                env.foreground.interaction_started()
                env.foreground.interaction_finished()
                finished.set()

            thread = threading.Thread(target=foreground_action)
            thread.start()
            thread.join(1.0)
            assert finished.is_set(), "foreground advanced while dreaming blocked"
            assert env.scheduler.running
        finally:
            release.set()
            env.scheduler.stop()

        assert not env.scheduler.running
        # The in-flight run completed both model phases (consolidate + explore).
        assert len(env.chat.calls) == 2
        assert env.scheduler.last_error is None


class _FakeSpeaker:
    def __init__(self, replies: list[str]) -> None:
        self._replies = iter(replies)
        self.calls: list[tuple[list[dict], str]] = []
        self.closed = False

    def speak(self, messages: list[dict], scene: str) -> str:
        self.calls.append(([dict(message) for message in messages], scene))
        return next(self._replies)

    def close(self) -> None:
        self.closed = True


class _FakeNoticeWorker:
    def __init__(self) -> None:
        self.stopped = False

    def submit(self, turns) -> None:
        pass

    def stop(self) -> None:
        self.stopped = True


def test_companion_turn_runs_while_dreaming_worker_is_busy(tmp_path):
    clock = _FakeClock(1000.0)
    started = threading.Event()
    release = threading.Event()

    def on_call(chat, kwargs):
        started.set()
        release.wait(2)

    chat = _FakeChat(on_call=on_call)
    with _env(tmp_path, clock, chat=chat) as env:
        env.queue.enqueue("event", importance=3.0, source_id="s1")
        clock.advance(300.0)
        env.scheduler.start()
        assert started.wait(2)

        session = Session("seed", scene_description="a room", who="subj_user")
        speaker = _FakeSpeaker(["reply"])
        worker = _FakeNoticeWorker()
        companion = Companion(
            session=session,
            memory=env.memory,
            relationship=None,
            speaker=speaker,
            worker=worker,
            foreground=env.foreground,
            scheduler=env.scheduler,
        )
        turn_done = threading.Event()

        def run_turn():
            companion.turn("hello")
            turn_done.set()

        thread = threading.Thread(target=run_turn)
        thread.start()
        thread.join(1.0)
        assert turn_done.is_set(), "Dreaming blocked a foreground turn"
        assert speaker.calls

        release.set()
        with patch("session.continuity.summarize_session", return_value=""):
            companion.close()
        assert worker.stopped
        assert not env.scheduler.running


def test_notice_worker_generation_hooks_forward_to_foreground():
    clock = _FakeClock(1000.0)
    foreground = ForegroundActivity(clock=clock)
    worker = NoticeWorker(lambda job, before_lane: None, foreground=foreground)

    worker.generation_started()
    assert foreground.busy
    worker.generation_finished()
    assert not foreground.busy

    clock.advance(300.0)
    assert foreground.is_strictly_idle(300.0)


def test_playback_worker_emits_busy_edges(tmp_path):
    class _Player:
        def write(self, chunk: bytes) -> None:
            pass

        def close(self) -> None:
            pass

    states: list[bool] = []
    events = {True: threading.Event(), False: threading.Event()}

    def on_busy(busy: bool) -> None:
        states.append(busy)
        events[busy].set()

    worker = PlaybackWorker(_Player, on_busy_change=on_busy)
    try:
        audio_q = worker.open_turn()
        assert events[True].is_set()
        assert worker.busy
        audio_q.put(b"chunk")
        audio_q.put(None)
        assert events[False].wait(2), "playback did not report idle"
        assert not worker.busy
    finally:
        worker.close()
    assert states == [True, False]


def test_injected_ephemeral_companion_ignores_scheduler_and_writes_nothing(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)

    class _ExplodingScheduler:
        def start(self):
            raise AssertionError("scheduler started in ephemeral mode")

        def stop(self):
            raise AssertionError("scheduler stopped in ephemeral mode")

    try:
        session = Session("seed", scene_description="a room", who="subj_user")
        speaker = _FakeSpeaker(["hi"])
        worker = _FakeNoticeWorker()
        companion = Companion(
            session=session,
            memory=memory,
            relationship=None,
            speaker=speaker,
            worker=worker,
            ephemeral=True,
            scheduler=_ExplodingScheduler(),
        )
        assert companion.scheduler is None
        companion.turn("hello")
        companion.close()

        assert _table_counts(
            path, ("experience_events", "dream_requests", "dreaming_runs")
        ) == (0, 0, 0)
    finally:
        memory.close()


def test_open_ephemeral_does_not_open_queue_or_start_scheduler(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)

    class _FakePlayback:
        def close(self) -> None:
            pass

    try:
        with (
            patch("runtime.companion._open_memory", return_value=memory),
            patch("runtime.companion._open_relationship", return_value=None),
            patch("runtime.companion._open_experience_queue") as open_queue,
            patch(
                "runtime.companion.continuity.load",
                return_value=SimpleNamespace(scene=None, summary=None),
            ),
            patch("runtime.companion.build_opening_seed", return_value="seed"),
            patch("runtime.companion.load_persona", return_value="persona"),
            patch("runtime.companion._warmup_chat_model"),
            patch("runtime.companion.FishAudio", return_value=object()),
            patch("runtime.companion.PlaybackWorker", return_value=_FakePlayback()),
            patch("runtime.companion.DreamingScheduler") as scheduler_cls,
        ):
            companion = Companion.open(ephemeral=True)
            try:
                assert companion.ephemeral is True
                assert companion.scheduler is None
                assert open_queue.call_count == 0
                assert scheduler_cls.call_count == 0
            finally:
                companion.close()

        assert _table_counts(
            path, ("experience_events", "dream_requests", "dreaming_runs")
        ) == (0, 0, 0)
    finally:
        memory.close()


def test_open_non_ephemeral_starts_and_stops_scheduler(tmp_path):
    path = tmp_path / "memory.sqlite3"
    memory = Memory(path)

    class _FakePlayback:
        def close(self) -> None:
            pass

    class _FakeQueue:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    queue = _FakeQueue()
    try:
        with (
            patch("runtime.companion._open_memory", return_value=memory),
            patch("runtime.companion._open_relationship", return_value=None),
            patch("runtime.companion._open_experience_queue", return_value=queue),
            patch(
                "runtime.companion.continuity.load",
                return_value=SimpleNamespace(scene=None, summary=None),
            ),
            patch("runtime.companion.build_opening_seed", return_value="seed"),
            patch("runtime.companion.load_persona", return_value="persona"),
            patch("runtime.companion._warmup_chat_model"),
            patch("runtime.companion.FishAudio", return_value=object()),
            patch("runtime.companion.PlaybackWorker", return_value=_FakePlayback()),
            patch("runtime.companion.DreamingScheduler") as scheduler_cls,
        ):
            companion = Companion.open(ephemeral=False)
            scheduler_cls.assert_called_once()
            assert companion.scheduler is scheduler_cls.return_value
            scheduler_cls.return_value.start.assert_called_once_with()
            companion.close()
            scheduler_cls.return_value.stop.assert_called_once_with()
            assert queue.closed
    finally:
        memory.close()
