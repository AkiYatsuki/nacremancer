"""Ticket #9: the retrieval benchmark must compare semantic vs keyword.

The bundled decision is recorded in ``docs/memory/retrieval-benchmark.md``:
the built-in hashing index did not beat keyword recall, so no embedding
dependency is kept on by default (MEMORY.md §10 Phase 4).
"""

import unittest
from pathlib import Path

from brain.memory.benchmark import CASES, run_benchmark
from brain.memory.retrieval import HashingEmbedder

DOC = Path(__file__).resolve().parents[1] / "docs" / "memory" / "retrieval-benchmark.md"


class TestRetrievalBenchmark(unittest.TestCase):
    def test_reports_recall_and_false_memory_rates(self) -> None:
        result = run_benchmark(embedder=HashingEmbedder())

        self.assertGreaterEqual(result["cases"], 30)
        self.assertLessEqual(result["cases"], 50)
        for key in (
            "keyword_paraphrase_recall",
            "semantic_paraphrase_recall",
            "keyword_false_memory_rate",
            "semantic_false_memory_rate",
        ):
            self.assertGreaterEqual(result[key], 0.0)
            self.assertLessEqual(result[key], 1.0)

        # Distinctive keyword probes must still hit every seeded episode.
        self.assertEqual(result["keyword_probe_recall"], 1.0)
        self.assertEqual(result["semantic_probe_recall"], 1.0)

    def test_cases_are_ani_specific_and_multilingual(self) -> None:
        self.assertEqual(len({case["name"] for case in CASES}), len(CASES))
        for case in CASES:
            for field in ("memory", "message", "keyword", "paraphrase", "abstain"):
                self.assertTrue(case[field], f"{case['name']} missing {field}")
        # Realistic Ani conversations mix Chinese and English.
        has_cjk = any(
            any("\u4e00" <= ch <= "\u9fff" for ch in c["memory"]) for c in CASES
        )
        has_ascii = any(c["memory"].isascii() for c in CASES)
        self.assertTrue(has_cjk and has_ascii)

    def test_keyword_only_run_matches_itself(self) -> None:
        result = run_benchmark(embedder=None)
        self.assertIsNone(result["embedder"])
        self.assertEqual(
            result["keyword_paraphrase_recall"], result["semantic_paraphrase_recall"]
        )
        self.assertFalse(result["semantic_improved"])

    def test_decision_is_recorded(self) -> None:
        self.assertTrue(DOC.exists(), "benchmark results must be recorded")
        text = DOC.read_text(encoding="utf-8")
        self.assertIn("false-memory", text)
        self.assertIn("decision", text.lower())


if __name__ == "__main__":
    unittest.main()
