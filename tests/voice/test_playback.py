"""Playback ordering tests for the decoupled reply pipeline.

``chat.speak`` now returns as soon as the LLM stream ends; playback happens in a
background :class:`PlaybackWorker`. These tests pin the contract that keeps that
safe: replies play one at a time, in submit order, one player per reply, and a
silent reply never opens a player. Uses a fake player, so it never spawns ffplay.
"""

import threading
import unittest

from nacremancer.voice.playback import PlaybackWorker


class _FakePlayer:
    def __init__(self, log, index):
        self._log = log
        self.index = index
        self.closed = False

    def write(self, chunk: bytes) -> None:
        self._log.append((self.index, chunk))

    def close(self) -> None:
        self.closed = True


class _Factory:
    def __init__(self):
        self.log = []
        self.players = []

    def __call__(self):
        player = _FakePlayer(self.log, len(self.players))
        self.players.append(player)
        return player


class PlaybackWorkerTest(unittest.TestCase):
    def test_replies_play_in_submit_order(self):
        factory = _Factory()
        worker = PlaybackWorker(factory)
        try:
            done1, done2 = threading.Event(), threading.Event()
            q1 = worker.open_turn(on_done=done1.set)
            q2 = worker.open_turn(on_done=done2.set)

            # Fill the *second* turn first: submit order must still win.
            q2.put(b"b1")
            q2.put(b"b2")
            q2.put(None)
            q1.put(b"a1")
            q1.put(b"a2")
            q1.put(None)

            self.assertTrue(done1.wait(2), "first turn never finished")
            self.assertTrue(done2.wait(2), "second turn never finished")
        finally:
            worker.close()

        # One player per reply, first reply fully before the second.
        self.assertEqual(
            factory.log,
            [(0, b"a1"), (0, b"a2"), (1, b"b1"), (1, b"b2")],
        )
        self.assertEqual([p.closed for p in factory.players], [True, True])

    def test_silent_turn_does_not_open_player(self):
        factory = _Factory()
        worker = PlaybackWorker(factory)
        try:
            done = threading.Event()
            quiet = worker.open_turn(on_done=done.set)
            quiet.put(None)  # no audio at all
            self.assertTrue(done.wait(2))
        finally:
            worker.close()
        self.assertEqual(factory.players, [])

    def test_on_first_fires_once_before_first_chunk(self):
        factory = _Factory()
        worker = PlaybackWorker(factory)
        first_calls = []
        try:
            done = threading.Event()
            q = worker.open_turn(
                on_first=lambda: first_calls.append(1), on_done=done.set
            )
            q.put(b"one")
            q.put(b"two")
            q.put(None)
            self.assertTrue(done.wait(2))
        finally:
            worker.close()
        self.assertEqual(first_calls, [1])

    def test_failed_player_does_not_stop_later_turns(self):
        """A dead ffplay must not kill the worker or block the next reply."""
        written = []

        class _Player:
            def __init__(self, index):
                self.index = index

            def write(self, chunk):
                if self.index == 0:
                    raise BrokenPipeError()
                written.append((self.index, chunk))

            def close(self):
                if self.index == 0:
                    raise BrokenPipeError()

        players = []

        def factory():
            player = _Player(len(players))
            players.append(player)
            return player

        worker = PlaybackWorker(factory)
        try:
            done1, done2 = threading.Event(), threading.Event()
            q1 = worker.open_turn(on_done=done1.set)
            q2 = worker.open_turn(on_done=done2.set)
            q1.put(b"x")
            q1.put(None)
            q2.put(b"y")
            q2.put(None)
            self.assertTrue(done1.wait(2))
            self.assertTrue(done2.wait(2))
        finally:
            worker.close()

        self.assertEqual(written, [(1, b"y")])


if __name__ == "__main__":
    unittest.main()
