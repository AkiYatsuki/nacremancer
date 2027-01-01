"""Regression tests for the conversation-history invariant.

Covers the empty-assistant-turn edge case: when every generated fragment is
rejected, no assistant message is appended, so the next user turn must not
produce consecutive user roles, and the user's original text must be retained.
Also verifies trimming still preserves the invariant.
"""

import unittest

from nacremancer.session.history import append_user, maybe_trim_history, trim_history

SEED = {"role": "user", "content": "you are Ani"}
MAX = 12
HIGH_WATER = MAX + 6


def roles(messages):
    return [m["role"] for m in messages]


class TestEmptyAssistantTurn(unittest.TestCase):
    def test_all_degenerate_then_normal_user_turn(self):
        # Settled conversation: seed user + the opening assistant reply.
        messages = [dict(SEED), {"role": "assistant", "content": "opening"}]

        # Turn 1: user speaks; assistant reply is empty (all output rejected),
        # so append_assistant("") is a no-op and nothing is appended.
        append_user(messages, "first user message")

        # Turn 2: another normal user turn.
        append_user(messages, "second user message")

        self.assertEqual(roles(messages), ["user", "assistant", "user"])
        # Both user utterances are retained, merged into the open user turn.
        self.assertIn("first user message", messages[-1]["content"])
        self.assertIn("second user message", messages[-1]["content"])

        # Turn 2 produces a normal assistant reply.
        messages.append({"role": "assistant", "content": "a reply"})
        self.assertEqual(roles(messages), ["user", "assistant", "user", "assistant"])
        # No two identical roles in a row.
        for i in range(1, len(messages)):
            self.assertNotEqual(messages[i - 1]["role"], messages[i]["role"])

    def test_normal_alternation_appends_separate_user_message(self):
        messages = [
            dict(SEED),
            {"role": "assistant", "content": "hi"},
        ]
        append_user(messages, "next")
        self.assertEqual(roles(messages), ["user", "assistant", "user"])
        self.assertEqual(messages[-1]["content"], "next")

    def test_user_message_not_discarded(self):
        messages = [dict(SEED)]
        append_user(messages, "keep me")
        self.assertIn("keep me", messages[-1]["content"])


class TestPersonaSeedProtection(unittest.TestCase):
    """The persona seed stays a stable prefix in the normal (greeted) session."""

    def test_first_user_input_creates_separate_message(self):
        # Normal case: the opening greeting left an assistant turn after the seed.
        messages = [dict(SEED), {"role": "assistant", "content": "hi"}]
        original = dict(messages[0])

        append_user(messages, "hello Ani")

        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[0], original)
        self.assertEqual(messages[0]["content"], SEED["content"])
        self.assertEqual(messages[2]["role"], "user")
        self.assertEqual(messages[2]["content"], "hello Ani")

    def test_seed_is_byte_for_byte_unchanged(self):
        seed_content = "persona seed\nwith multiple lines\n" + "x" * 50
        messages = [
            {"role": "user", "content": seed_content},
            {"role": "assistant", "content": "hi"},
        ]

        append_user(messages, "first input")

        self.assertEqual(messages[0]["content"], seed_content)
        self.assertNotIn("first input", messages[0]["content"])

    def test_empty_opening_merges_first_input_into_seed(self):
        # Degenerate case: the opening reply was empty, so no assistant turn was
        # appended. A separate user message would be two users in a row and the
        # chat template would reject it (400), so the input must merge.
        messages = [dict(SEED)]

        append_user(messages, "hello Ani")

        self.assertEqual(roles(messages), ["user"])
        self.assertIn("hello Ani", messages[-1]["content"])
        self.assertIn(SEED["content"], messages[-1]["content"])

    def test_trim_history_never_modifies_seed(self):
        messages = [dict(SEED)]
        for i in range(20):
            messages.append({"role": "user", "content": f"u{i}"})
            messages.append({"role": "assistant", "content": f"a{i}"})
        seed_before = dict(messages[0])

        trimmed = trim_history(messages, MAX)

        self.assertEqual(trimmed[0], seed_before)
        self.assertIs(trimmed[0], messages[0])
        # Seed is followed by an assistant turn, never merged/appended into.
        self.assertEqual(trimmed[1]["role"], "assistant")


class TestTrimHistory(unittest.TestCase):
    def _alternating(self, turns):
        messages = [dict(SEED)]
        for i in range(turns):
            messages.append({"role": "user", "content": f"u{i}"})
            messages.append({"role": "assistant", "content": f"a{i}"})
        return messages

    def test_short_history_unchanged_object(self):
        messages = self._alternating(1)
        self.assertIs(trim_history(messages, MAX), messages)

    def test_long_history_trims_and_starts_with_assistant(self):
        messages = self._alternating(20)
        trimmed = trim_history(messages, MAX)
        self.assertEqual(trimmed[0], SEED)
        self.assertLessEqual(len(trimmed), MAX + 1)
        self.assertEqual(trimmed[1]["role"], "assistant")

    def test_trim_then_append_preserves_alternation(self):
        messages = self._alternating(20)
        messages = trim_history(messages, MAX)
        # Simulate an empty assistant turn: last message may be user or assistant
        # depending on parity; append_user must never create user-after-user.
        append_user(messages, "new input")
        r = roles(messages)
        for i in range(1, len(r)):
            self.assertFalse(r[i - 1] == r[i] == "user")


class TestBatchedTrim(unittest.TestCase):
    """High-water / low-water trimming must not rewrite the prompt every turn."""

    def _alternating(self, turns):
        messages = [dict(SEED)]
        for i in range(turns):
            messages.append({"role": "user", "content": f"u{i}"})
            messages.append({"role": "assistant", "content": f"a{i}"})
        return messages

    def test_below_or_at_high_water_not_trimmed(self):
        below = self._alternating(8)  # len 17
        at = below + [{"role": "user", "content": "open"}]  # len 18
        for messages in (below, at):
            self.assertLessEqual(len(messages), HIGH_WATER)
            self.assertIs(maybe_trim_history(messages, MAX, HIGH_WATER), messages)

    def test_exceeding_high_water_trims_exactly_once(self):
        messages = self._alternating(9)  # len 19
        self.assertGreater(len(messages), HIGH_WATER)

        trimmed = maybe_trim_history(messages, MAX, HIGH_WATER)
        self.assertIsNot(trimmed, messages)
        self.assertLessEqual(len(trimmed), MAX + 1)
        self.assertEqual(trimmed[1]["role"], "assistant")

        # Calling again before new turns must not trim a second time.
        self.assertIs(maybe_trim_history(trimmed, MAX, HIGH_WATER), trimmed)

    def test_seed_is_preserved_untouched(self):
        messages = self._alternating(9)
        seed_before = dict(messages[0])

        trimmed = maybe_trim_history(messages, MAX, HIGH_WATER)

        self.assertEqual(trimmed[0], seed_before)
        self.assertIs(trimmed[0], messages[0])

    def test_trim_is_suffix_with_valid_alternation(self):
        messages = self._alternating(12)  # len 25
        trimmed = maybe_trim_history(messages, MAX, HIGH_WATER)
        kept = trimmed[1:]

        # Only old messages are dropped; retained messages are not rewritten.
        self.assertEqual(kept, messages[-len(kept) :])
        r = roles(trimmed)
        self.assertEqual(r[0], "user")
        self.assertEqual(r[1], "assistant")
        for i in range(2, len(r)):
            self.assertNotEqual(r[i - 1], r[i])

    def test_open_user_turn_survives_trim_and_still_merges(self):
        messages = self._alternating(9)  # len 19, ends with assistant
        messages.append({"role": "user", "content": "open question"})  # len 20

        trimmed = maybe_trim_history(messages, MAX, HIGH_WATER)
        self.assertEqual(trimmed[-1]["role"], "user")
        self.assertIn("open question", trimmed[-1]["content"])

        # The unanswered turn recovery still merges instead of user-after-user.
        append_user(trimmed, "follow up")
        self.assertEqual(trimmed[-1]["role"], "user")
        self.assertIn("open question", trimmed[-1]["content"])
        self.assertIn("follow up", trimmed[-1]["content"])
        r = roles(trimmed)
        for i in range(1, len(r)):
            self.assertNotEqual(r[i - 1], r[i])

    def test_subsequent_turns_do_not_retrigger_trim(self):
        messages = maybe_trim_history(self._alternating(9), MAX, HIGH_WATER)

        for i in range(2):
            self.assertIs(maybe_trim_history(messages, MAX, HIGH_WATER), messages)
            append_user(messages, f"x{i}")
            messages.append({"role": "assistant", "content": f"y{i}"})

        self.assertLessEqual(len(messages), HIGH_WATER)
        self.assertIs(maybe_trim_history(messages, MAX, HIGH_WATER), messages)


if __name__ == "__main__":
    unittest.main()
