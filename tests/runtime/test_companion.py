"""Companion turn/close contract tests, using fake speaker and worker."""

import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from nacremancer.memory import Memory, SQLite, remember_node
from nacremancer.system_one.notice_worker import NoticeJob
from nacremancer.runtime.companion import (
    Companion,
    _open_memory,
    _open_relationship,
    _run_session_dream,
    ephemeral_session_enabled,
    make_notice_runner,
)
from nacremancer.session.session import Session


class _FakeSpeaker:
    def __init__(self, replies: list[str], events: list[str] | None = None) -> None:
        self._replies = iter(replies)
        self.calls: list[tuple[list[dict], str]] = []
        self.closed = False
        self._events = events

    def speak(self, messages: list[dict], scene: str) -> str:
        self.calls.append(([dict(m) for m in messages], scene))
        if self._events is not None:
            self._events.append("speak")
        return next(self._replies)

    def close(self) -> None:
        self.closed = True
        if self._events is not None:
            self._events.append("speaker.close")


class _FakeWorker:
    def __init__(self, events: list[str] | None = None) -> None:
        self.submitted: list[list[dict]] = []
        self.jobs: list[dict] = []
        self.stopped = False
        self._events = events

    def submit(
        self,
        new_turn,
        *,
        history=(),
        session_id=None,
        turn_id=None,
        with_whom=None,
    ) -> None:
        self.submitted.append([dict(t) for t in new_turn])
        self.jobs.append(
            {
                "new_turn": [dict(t) for t in new_turn],
                "history": [dict(t) for t in history],
                "session_id": session_id,
                "turn_id": turn_id,
                "with_whom": with_whom,
            }
        )
        if self._events is not None:
            self._events.append("worker.submit")

    def stop(self) -> None:
        self.stopped = True
        if self._events is not None:
            self._events.append("worker.stop")


class CompanionTest(unittest.TestCase):
    def test_opening_speaks_seed_and_persists_reply(self):
        session = Session("seed", scene_description="a room")
        speaker = _FakeSpeaker(["hello"])
        worker = _FakeWorker()
        companion = Companion(
            session=session,
            memory=None,
            relationship=None,
            speaker=speaker,
            worker=worker,
        )

        companion.opening()

        self.assertEqual(
            session.messages[-1], {"role": "assistant", "content": "hello"}
        )
        prompt, scene = speaker.calls[0]
        self.assertEqual(prompt, [{"role": "user", "content": "seed"}])
        self.assertEqual(scene, "a room")

    def test_turn_adds_user_speaks_persists_then_submits_snapshot(self):
        events: list[str] = []
        session = Session("seed", scene_description="a room")
        speaker = _FakeSpeaker(["hi back", "sure"], events)
        worker = _FakeWorker(events)
        companion = Companion(
            session=session,
            memory=None,
            relationship=None,
            speaker=speaker,
            worker=worker,
            notice_rounds=1,
        )

        companion.turn("hello")
        companion.turn("again")

        # The first real user line merges into the seed message (append_user).
        self.assertEqual(
            [m["role"] for m in session.messages],
            ["user", "assistant", "user", "assistant"],
        )
        self.assertIn("hello", session.messages[0]["content"])
        self.assertEqual(session.messages[-1]["content"], "sure")
        self.assertEqual(events, ["speak", "worker.submit", "speak", "worker.submit"])
        # The notice snapshot already carries this turn's reply, and is a copy.
        self.assertEqual(
            worker.submitted[-1],
            [
                {"role": "user", "content": "again"},
                {"role": "assistant", "content": "sure"},
            ],
        )
        # Prompt handed to the speaker includes the current user turn.
        prompt, _ = speaker.calls[-1]
        self.assertIn("again", prompt[-1]["content"])
        # With notice_rounds=1 there is no prior history; the job still carries
        # the current turn exactly.
        self.assertEqual(worker.jobs[-1]["history"], [])
        self.assertEqual(worker.jobs[-1]["new_turn"], worker.submitted[-1])

    def test_turn_splits_current_turn_from_history(self):
        session = Session("seed", scene_description="a room", who="subj_user")
        speaker = _FakeSpeaker(["opening", "r1", "r2"])
        worker = _FakeWorker()
        companion = Companion(
            session=session,
            memory=None,
            relationship=None,
            speaker=speaker,
            worker=worker,
            notice_rounds=2,
        )

        companion.opening()
        companion.turn("u1")
        companion.turn("u2")

        first, second = worker.jobs
        self.assertEqual(
            first["history"], [{"role": "assistant", "content": "opening"}]
        )
        self.assertEqual(
            first["new_turn"],
            [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "r1"},
            ],
        )
        self.assertEqual(
            second["history"],
            [
                {"role": "user", "content": "u1"},
                {"role": "assistant", "content": "r1"},
            ],
        )
        self.assertEqual(
            second["new_turn"],
            [
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "r2"},
            ],
        )
        self.assertEqual(second["session_id"], session.session_id)
        self.assertEqual(second["turn_id"], 2)
        self.assertEqual(second["with_whom"], "subj_user")

    def test_close_tears_down_speaker_before_worker_drain(self):
        events: list[str] = []
        session = Session("seed", scene_description="a room")
        speaker = _FakeSpeaker([], events)
        worker = _FakeWorker(events)
        companion = Companion(
            session=session,
            memory=None,
            relationship=None,
            speaker=speaker,
            worker=worker,
        )

        companion.close()

        self.assertEqual(events, ["speaker.close", "worker.stop"])
        self.assertTrue(speaker.closed)
        self.assertTrue(worker.stopped)

    def test_close_writes_session_continuity_with_temp_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = Memory(Path(tmp) / "memory.sqlite3")
            try:
                session = Session(
                    "seed", scene_description="a rain-soaked street", who="subj_user"
                )
                speaker = _FakeSpeaker(["hi", "again"])
                worker = _FakeWorker()
                companion = Companion(
                    session=session,
                    memory=memory,
                    relationship=None,
                    speaker=speaker,
                    worker=worker,
                )
                # Two user turns: the first merges into the seed, so ``turns``
                # only becomes 1 on the second (existing Session semantics).
                companion.turn("hello")
                companion.turn("hello again")
                with patch(
                    "nacremancer.session.continuity.summarize_session",
                    return_value="We greeted each other.",
                ):
                    companion.close()

                entries = memory.recall("", topic="session_scene")
                self.assertEqual(entries[0].content, "a rain-soaked street")
                summaries = memory.recall("", topic="session_summary")
                self.assertEqual(summaries[0].content, "We greeted each other.")
            finally:
                memory.close()

    def test_open_helpers_use_read_only_stores_in_ephemeral(self):
        with (
            patch("nacremancer.runtime.companion.Memory") as memory_cls,
            patch("nacremancer.runtime.companion.Relationship") as relationship_cls,
        ):
            memory_cls.return_value = object()
            relationship_cls.return_value = object()
            _open_memory(read_only=True)
            _open_relationship(ensure_subjects=False, read_only=True)
            memory_cls.assert_called_once_with(read_only=True)
            relationship_cls.assert_called_once_with(read_only=True)

    def test_ephemeral_env_var_controls_temporary_mode(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(ephemeral_session_enabled())
        for raw in ("0", "false", "NO", " off "):
            with patch.dict(os.environ, {"NACRE_MEMORY_WRITE": raw}, clear=True):
                self.assertTrue(ephemeral_session_enabled())
        for raw in ("1", "true", "yes", "on"):
            with patch.dict(os.environ, {"NACRE_MEMORY_WRITE": raw}, clear=True):
                self.assertFalse(ephemeral_session_enabled())

    def test_ephemeral_skips_notice_memory_and_relationship_writes(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = Memory(Path(tmp) / "memory.sqlite3")
            try:
                session = Session(
                    "seed", scene_description="a rain-soaked street", who="subj_user"
                )
                seen: list[tuple[object, object]] = []

                class _ReadRelationship:
                    def get_record(self, *args, **kwargs):
                        return None

                def fake_notice(context, *, memory=None, relationship=None, **kwargs):
                    seen.append((memory, relationship))

                runner = make_notice_runner(
                    session=session,
                    memory=memory,
                    relationship=_ReadRelationship(),
                    ephemeral=True,
                    notice_fn=fake_notice,
                )
                runner(
                    NoticeJob(new_turn=({"role": "user", "content": "hi"},)),
                    lambda: None,
                )
                self.assertEqual(seen, [(None, None)])
            finally:
                memory.close()

    def test_ephemeral_still_injects_recalled_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = Memory(Path(tmp) / "memory.sqlite3")
            try:
                memory.remember("User loves jazz.", with_whom="subj_user")
                session = Session("seed", scene_description="a room", who="subj_user")
                speaker = _FakeSpeaker(["hello", "hi"])
                worker = _FakeWorker()
                companion = Companion(
                    session=session,
                    memory=memory,
                    relationship=None,
                    speaker=speaker,
                    worker=worker,
                    ephemeral=True,
                )

                companion.opening()
                companion.turn("jazz")

                prompt, _ = speaker.calls[-1]
                self.assertIn("User loves jazz.", prompt[1]["content"])
            finally:
                memory.close()

    def test_ephemeral_skips_continuity_record_and_boundary_writes(self):
        class _ReadRelationship:
            def __init__(self) -> None:
                self.write_called = False

            def get_record(self, *args, **kwargs):
                return None

            def create_record(self, *args, **kwargs):
                self.write_called = True
                raise RuntimeError("unexpected write")

            def on_session_boundary(self, *args, **kwargs):
                self.write_called = True
                raise RuntimeError("unexpected write")

        with tempfile.TemporaryDirectory() as tmp:
            memory = Memory(Path(tmp) / "memory.sqlite3")
            relationship = _ReadRelationship()
            try:
                session = Session(
                    "seed", scene_description="a rain-soaked street", who="subj_user"
                )
                speaker = _FakeSpeaker(["hi", "again"])
                worker = _FakeWorker()
                companion = Companion(
                    session=session,
                    memory=memory,
                    relationship=relationship,
                    speaker=speaker,
                    worker=worker,
                    ephemeral=True,
                )
                companion.turn("hello")
                companion.turn("hello again")
                companion.close()

                self.assertFalse(relationship.write_called)
                self.assertEqual(memory.recall(""), [])
            finally:
                memory.close()

    def test_turn_survives_a_failing_relationship_store(self):
        class _BrokenRelationship:
            def __getattr__(self, name):
                raise RuntimeError("store unavailable")

        session = Session("seed", scene_description="a room")
        speaker = _FakeSpeaker(["hi back"])
        worker = _FakeWorker()
        companion = Companion(
            session=session,
            memory=None,
            relationship=_BrokenRelationship(),
            speaker=speaker,
            worker=worker,
        )

        companion.turn("hello")

        self.assertEqual(
            session.messages[-1], {"role": "assistant", "content": "hi back"}
        )
        self.assertEqual(len(worker.submitted), 1)

    def test_dream_skips_ephemeral_and_unconfigured_runner(self):
        session = Session("seed", scene_description="a room")
        runner_called = []

        def runner(*args, **kwargs):
            runner_called.append((args, kwargs))
            return [{"stop_reason": "done"}]

        ephemeral = Companion(
            session=session,
            memory=None,
            relationship=None,
            speaker=_FakeSpeaker([]),
            worker=_FakeWorker(),
            ephemeral=True,
            dream_runner=runner,
        )
        self.assertEqual(ephemeral.dream(), [])
        self.assertEqual(runner_called, [])

        unconfigured = Companion(
            session=session,
            memory=None,
            relationship=None,
            speaker=_FakeSpeaker([]),
            worker=_FakeWorker(),
        )
        self.assertEqual(unconfigured.dream(), [])

    def test_dream_delegates_with_memory_path_and_session_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            memory = Memory(Path(tmp) / "memory.sqlite3")
            try:
                started = datetime(2026, 12, 25, 1, 0, tzinfo=timezone.utc)
                called = {}

                def runner(db_path, *, since):
                    called["db_path"] = db_path
                    called["since"] = since
                    return [{"stop_reason": "done"}]

                companion = Companion(
                    session=Session("seed", scene_description="a room"),
                    memory=memory,
                    relationship=None,
                    speaker=_FakeSpeaker([]),
                    worker=_FakeWorker(),
                    session_started_at=started,
                    dream_runner=runner,
                )

                reports = companion.dream()

                self.assertEqual(reports, [{"stop_reason": "done"}])
                self.assertEqual(called["db_path"], memory.path)
                self.assertEqual(called["since"], started)
            finally:
                memory.close()

    def test_dream_swallows_runner_failure(self):
        def broken_runner(*args, **kwargs):
            raise RuntimeError("dream unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            memory = Memory(Path(tmp) / "memory.sqlite3")
            try:
                companion = Companion(
                    session=Session("seed", scene_description="a room"),
                    memory=memory,
                    relationship=None,
                    speaker=_FakeSpeaker([]),
                    worker=_FakeWorker(),
                    dream_runner=broken_runner,
                )
                self.assertEqual(companion.dream(), [])
            finally:
                memory.close()

    def test_run_session_dream_builds_model_once_per_run(self):
        class _ScriptedModel:
            def __init__(self, decisions):
                self._decisions = list(decisions)
                self.calls = 0

            def decide(self, *, context, budget):
                self.calls += 1
                return self._decisions.pop(0)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "memory.sqlite3"
            store = SQLite(path)
            try:
                fact_id = remember_node(
                    store,
                    "User loves jazz.",
                    topic="🎸 Music",
                    now="2026-12-25T01:00:00+00:00",
                )
            finally:
                store.close()
            model = _ScriptedModel(
                [
                    {
                        "action": "create_association",
                        "content": "User is musical.",
                        "topic": "🎵 music",
                        "source_ids": [fact_id],
                        "confidence": 0.6,
                    },
                    {"action": "finish", "reason": "done"},
                ]
            )
            builds = []

            def fake_build():
                builds.append(1)
                return model

            with patch("nacremancer.runtime.companion.build_dream_model", side_effect=fake_build):
                reports = _run_session_dream(
                    path,
                    since=datetime(2026, 12, 25, 0, 30, tzinfo=timezone.utc),
                )

            self.assertEqual(len(builds), 1)
            self.assertEqual(len(reports), 1)
            self.assertEqual(model.calls, 2)


if __name__ == "__main__":
    unittest.main()
