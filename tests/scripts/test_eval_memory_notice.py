"""Tests for the memory notice evaluation sample sets."""

from __future__ import annotations

from scripts.eval.eval_memory_notice import FRESH_SAMPLES, SAMPLES


def _assert_well_formed(samples: list[dict]) -> None:
    ids = [s["id"] for s in samples]
    assert len(ids) == len(set(ids)), "duplicate sample ids"
    for sample in samples:
        assert isinstance(sample["expected"], bool)
        assert isinstance(sample["category"], str) and sample["category"]
        dialogue = sample["dialogue"]
        assert set(dialogue) == {"User", "Assistant"}
        assert all(isinstance(text, str) and text.strip() for text in dialogue.values())


def test_dev_and_fresh_samples_are_well_formed():
    _assert_well_formed(SAMPLES)
    _assert_well_formed(FRESH_SAMPLES)


def test_fresh_samples_do_not_overlap_dev_set():
    dev_ids = {s["id"] for s in SAMPLES}
    fresh_ids = {s["id"] for s in FRESH_SAMPLES}
    assert dev_ids.isdisjoint(fresh_ids)

    dev_dialogues = {tuple(sorted(s["dialogue"].items())) for s in SAMPLES}
    fresh_dialogues = {tuple(sorted(s["dialogue"].items())) for s in FRESH_SAMPLES}
    assert dev_dialogues.isdisjoint(fresh_dialogues)


def test_fresh_samples_cover_both_labels():
    expected = [s["expected"] for s in FRESH_SAMPLES]
    assert any(expected)
    assert not all(expected)
