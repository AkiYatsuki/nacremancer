"""Focused tests for the output guard and its history/TTS routing contract.

These tests exercise ``brain.language.output_guard.classify``, the exact
decision function used by ``chat.py:produce`` to decide whether a generated
sentence is kept in history, sent to emotion analysis, and handed to TTS.

No network, model, or audio dependencies are used.
"""

import re
import unittest

from brain.language.output_guard import classify, is_meaningful_output, sanitize

# Exact line-248 incident: one sentence, coherent English followed by a large
# Unicode symbol sequence.
LINE_248_FIXTURE = (
    "Yeah nah fair point probably came across way stronger than intended 😅 "
    "Just been feeling extra frustrated lately tbh mostly cuz other ppl acting "
    "entitled expecting everything following their arbitrary rulesets while "
    "simultaneously ignoring actual reality context nuance differences "
    "individuality creativity innovation etc but whutevs "
    "╰()╯~♡~♡~✧•˖¤⁺§₊☆★·⋅–₌–≳∂φθω⚡❀∋αλ=δxγεβμνσρtπq²w³v¹uµτχτξϴ"
    "─(≫‿‼)──◉＞＾•‘“”∙。"
)


def _said(sentence: str) -> str:
    """Mirror chat.py's action-stripping step."""
    return re.sub(r"\*[^*]*\*", "", sentence).replace("*", "").strip()


def run_pipeline(sentences):
    """Mirror the routing in chat.py:produce.

    Returns (history, analyzed, tts, rejected) where ``history`` is the
    concatenation that would be appended as the assistant message.
    """
    history: list[str] = []
    analyzed: list[str] = []
    tts: list[str] = []
    rejected: list[str] = []
    for sentence in sentences:
        said = _said(sentence)
        decision = classify(sentence, said)
        if decision == "reject":
            rejected.append(sentence)
            continue
        if decision == "silent":
            history.append(sentence)
            continue
        clean_sentence = sanitize(sentence)
        clean_said = sanitize(said)
        history.append(clean_sentence)
        if not clean_said:
            continue
        analyzed.append(clean_said)
        tts.append(clean_said)
    return "".join(history), analyzed, tts, rejected


class TestMeaningfulOutput(unittest.TestCase):
    def test_normal_short_responses_are_kept(self):
        for text in ["Yeah.", "ok", "What?", "No.", "Hm.", "wait—", "haha 😂", "I"]:
            with self.subTest(text=text):
                self.assertTrue(is_meaningful_output(text))

    def test_punctuation_only_fragments_rejected(self):
        for text in ["...", "!!!", "?!?", "。", "—", "……"]:
            with self.subTest(text=text):
                self.assertFalse(is_meaningful_output(text))
                self.assertEqual(classify(text, text), "reject")

    def test_unicode_symbol_garbage_rejected(self):
        garbage = [
            "×✨”•.",
            "______",
            ">..",
            "_.",
            "<_.",
            "__.",
            # Line-248 style degeneration artifact.
            (
                "╰()╯~♡~♡~✧•˖¤⁺§₊☆★·⋅–₌–≳∂φθω⚡❀∋αλ=δxγεβμνσρtπq²w³"
                "v¹uµτχψζηξϴ─(≫‿‼)──◉＞＾•‘“”∙。"
            ),
        ]
        for text in garbage:
            with self.subTest(text=text[:24]):
                self.assertFalse(is_meaningful_output(text))
                self.assertEqual(classify(text, text), "reject")

    def test_meaningful_text_then_malformed_fragments(self):
        self.assertTrue(is_meaningful_output("Anywhooo still down bae??"))
        self.assertTrue(
            is_meaningful_output(
                "A mischievous smirk crosses my face as memories flood back."
            )
        )


class TestPipelineRouting(unittest.TestCase):
    def test_rejected_fragments_excluded_from_history(self):
        sentences = [
            "Some real words here.",
            "×✨”•.",
            "______",
            ">..",
            "Anywhooo still down bae??",
        ]
        history, analyzed, tts, rejected = run_pipeline(sentences)

        self.assertEqual(rejected, ["×✨”•.", "______", ">.."])
        self.assertIn("Some real words here.", history)
        self.assertIn("Anywhooo still down bae??", history)
        for junk in rejected:
            self.assertNotIn(junk, history)
            self.assertNotIn(junk, analyzed)
            self.assertNotIn(junk, tts)

    def test_valid_text_reaches_analysis_and_tts(self):
        sentences = ["Yeah.", "×✨”•.", "What?", "______"]
        _, analyzed, tts, rejected = run_pipeline(sentences)

        self.assertEqual(analyzed, ["Yeah.", "What?"])
        self.assertEqual(tts, ["Yeah.", "What?"])
        self.assertEqual(rejected, ["×✨”•.", "______"])

    def test_action_only_sentence_kept_but_not_spoken(self):
        history, analyzed, tts, rejected = run_pipeline(["*smiles*", "Real reply."])

        self.assertEqual(rejected, [])
        self.assertIn("*smiles*", history)
        self.assertIn("Real reply.", history)
        self.assertEqual(analyzed, ["Real reply."])
        self.assertEqual(tts, ["Real reply."])

    def test_all_garbage_yields_empty_history(self):
        history, analyzed, tts, _ = run_pipeline(["×✨”•.", "______", ">.."])
        self.assertEqual(history, "")
        self.assertEqual(analyzed, [])
        self.assertEqual(tts, [])


class TestMixedValidPlusGarbage(unittest.TestCase):
    """Regression for the line-248 incident (valid text + Unicode suffix)."""

    def test_fixture_is_meaningful_as_a_whole(self):
        # Documents the gap: the ratio guard alone would pass the whole string.
        self.assertTrue(is_meaningful_output(LINE_248_FIXTURE))
        self.assertEqual(classify(LINE_248_FIXTURE, LINE_248_FIXTURE), "speak")

    def test_sanitize_keeps_english_drops_symbol_suffix(self):
        cleaned = sanitize(LINE_248_FIXTURE)
        self.assertTrue(cleaned.endswith("whutevs"))
        self.assertIn("actual reality context nuance", cleaned)
        for junk in ["╰", "∂", "⚡", "§", "αλ", "∙", "。"]:
            self.assertNotIn(junk, cleaned)

    def test_malformed_suffix_cannot_reach_tts_or_history(self):
        history, analyzed, tts, rejected = run_pipeline([LINE_248_FIXTURE])
        for junk in ["╰", "∂", "⚡", "§", "αλ", "∙"]:
            self.assertNotIn(junk, history)
            self.assertNotIn(junk, analyzed)
            self.assertNotIn(junk, tts)
        self.assertEqual(analyzed, [sanitize(LINE_248_FIXTURE)])
        self.assertEqual(tts, [sanitize(LINE_248_FIXTURE)])
        self.assertEqual(rejected, [])


if __name__ == "__main__":
    unittest.main()
