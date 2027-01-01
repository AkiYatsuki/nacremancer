"""Speaker tests: guarded sentence routing, background synthesis, callbacks."""

import queue
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from nacremancer.voice.reply import Speaker


class _FakePlayback:
    def __init__(self) -> None:
        self.turns: list[queue.Queue] = []
        self.closed = False

    def open_turn(self, *, on_first=None, on_done=None):
        audio_q: queue.Queue = queue.Queue()
        self.turns.append(audio_q)
        return audio_q

    def close(self) -> None:
        self.closed = True


def _drain(audio_q: queue.Queue, timeout: float = 2.0) -> list[bytes]:
    items: list[bytes] = []
    while True:
        item = audio_q.get(timeout=timeout)
        if item is None:
            return items
        items.append(item)


class SpeakerTest(unittest.TestCase):
    def test_speak_routes_guarded_sentences_and_returns_history_text(self):
        playback = _FakePlayback()
        events: list[str] = []
        synthesized_texts: list[str] = []

        def fake_stream_with_retry(client, text_iter_factory, **kwargs):
            for text in text_iter_factory():
                synthesized_texts.append(text)
                yield b"audio"

        speaker = Speaker(
            playback=playback,
            client=object(),
            on_generate_start=lambda: events.append("start"),
            on_generate_end=lambda: events.append("end"),
        )
        sentences = ["*waves* Hello there.", "*nods*", "••••••••••"]
        with (
            patch("nacremancer.voice.reply.stream_tokens", return_value=iter(["ignored"])),
            patch("nacremancer.voice.reply.stream_sentences", return_value=iter(sentences)),
            patch(
                "nacremancer.voice.reply.analyze",
                return_value=SimpleNamespace(emotions=["calm"], delivery="soft"),
            ),
            patch(
                "nacremancer.voice.reply.tag_formatting",
                side_effect=lambda *, feeling, text: f"<tag>{text}",
            ),
            patch(
                "nacremancer.voice.reply.stream_with_retry",
                side_effect=fake_stream_with_retry,
            ),
        ):
            reply = speaker.speak([{"role": "user", "content": "hi"}], "a room")

        # History keeps action markup and the silent line, drops the reject.
        self.assertEqual(reply, "*waves* Hello there.*nods*")
        # TTS only sees the spoken text, tagged on the synthesizer side.
        self.assertEqual(synthesized_texts, ["<tag>Hello there."])
        # Audio chunks reach the turn's queue, terminated by the None sentinel.
        self.assertEqual(_drain(playback.turns[0]), [b"audio"])
        # The generate callbacks bracket the LLM stream in order.
        self.assertEqual(events, ["start", "end"])

        speaker.close()
        self.assertTrue(playback.closed)


if __name__ == "__main__":
    unittest.main()
