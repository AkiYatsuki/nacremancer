"""Summary prompt/parse contract for session continuity.

The model call is faked, so these tests are offline and never touch ``data/``.
"""

from __future__ import annotations

from nacremancer.session.summary import (
    build_summary_prompt,
    parse_summary,
    summarize_session,
)

TRANSCRIPT = [
    {"role": "user", "content": "let's make pasta"},
    {"role": "assistant", "content": "only if you don't burn the garlic again"},
    {"role": "user", "content": "rude. okay it's boiling"},
]


class _Message:
    def __init__(self, content: str) -> None:
        self.content = content


class _Response:
    def __init__(self, content: str) -> None:
        self.message = _Message(content)


class _FakeChat:
    def __init__(self, content: str | None = None, exc: Exception | None = None):
        self.content = content
        self.exc = exc
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if self.exc is not None:
            raise self.exc
        return _Response(self.content if self.content is not None else "")


class TestBuildPrompt:
    def test_transcript_is_rendered_by_speaker(self):
        prompt = build_summary_prompt(TRANSCRIPT)

        assert "User: let's make pasta" in prompt
        assert "Nova: only if you don't burn the garlic again" in prompt

    def test_blank_turns_are_skipped(self):
        prompt = build_summary_prompt(
            [{"role": "user", "content": "  "}, {"role": "assistant", "content": "hi"}]
        )

        assert "User:" not in prompt
        assert "Nova: hi" in prompt

    def test_long_transcripts_keep_the_tail_at_a_line_boundary(self):
        transcript = [
            {"role": "user", "content": f"line {index} " + "x" * 50}
            for index in range(20)
        ]

        prompt = build_summary_prompt(transcript, max_chars=200)

        # The most recent line survives and the prompt never starts mid-line.
        assert "line 19" in prompt
        assert "Transcript:\nUser:" in prompt


class TestParseSummary:
    def test_label_and_quotes_are_stripped(self):
        assert parse_summary('  Summary: "We cooked dinner."  ') == "We cooked dinner."

    def test_blank_abstains(self):
        assert parse_summary("   ") is None
        assert parse_summary(None) is None


class TestSummarizeSession:
    def test_fake_model_summary_is_returned(self):
        fake = _FakeChat("We made pasta and talked about her week.")

        result = summarize_session(TRANSCRIPT, chat_fn=fake)

        assert result == "We made pasta and talked about her week."
        assert len(fake.calls) == 1

    def test_empty_transcript_skips_the_model_call(self):
        fake = _FakeChat("unused")

        assert summarize_session([], chat_fn=fake) is None
        assert fake.calls == []

    def test_model_failure_abstains(self):
        fake = _FakeChat(exc=RuntimeError("offline"))

        assert summarize_session(TRANSCRIPT, chat_fn=fake) is None
