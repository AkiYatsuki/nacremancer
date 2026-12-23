"""Smoke tests for the minimal memory v2 graph skeleton."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from brain.memory import (
    ActionResult,
    DreamAction,
    DreamContext,
    Dreamer,
    ChatDreamModel,
    SQLite,
    attach_sources,
    build_dream_messages,
    build_dream_system_prompt,
    create_association,
    inspect_node,
    parse_dream_action,
    recall_nodes,
    remember_node,
    revise_association,
)


class MemoryV2TestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.path = Path(self._tmp.name) / "memory.sqlite3"
        self.store = SQLite(self.path)

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()


class TestRememberRecall(MemoryV2TestCase):
    def test_fact_round_trip(self):
        fact_id = remember_node(
            self.store,
            "User loves jazz.",
            topic="music",
            keywords=["jazz", " jazz ", ""],
            with_whom="subj_user",
            happened_at="2026-12-07T10:00:00+00:00",
        )

        node = recall_nodes(self.store, "jazz")[0]

        self.assertEqual(node.id, fact_id)
        self.assertEqual(node.type, "fact")
        self.assertEqual(node.topic, "music")
        self.assertEqual(node.keywords, ("jazz",))
        self.assertEqual(node.with_whom, "subj_user")
        self.assertEqual(node.happened_at, "2026-12-07T10:00:00+00:00")

    def test_recent_by_person_and_empty_abstains(self):
        remember_node(self.store, "Talked about music.", with_whom="subj_user")
        remember_node(self.store, "Talked about code.", with_whom="subj_other")
        remember_node(self.store, "Talked about dinner.", with_whom="subj_user")

        self.assertEqual(
            self.store.recent(with_whom="subj_user", limit=5)[0].content,
            "Talked about dinner.",
        )
        self.assertEqual(recall_nodes(self.store, ""), [])

    def test_imagination_is_excluded_from_recall(self):
        remember_node(self.store, "User likes tea.")
        from brain.memory import Node

        self.store.insert_node(
            Node(
                id="img1",
                type="imagination",
                content="Maybe user likes tea ceremonies.",
                created_at="2026-12-07T10:00:00+00:00",
            )
        )

        self.assertEqual(
            [node.type for node in recall_nodes(self.store, "tea")],
            ["fact"],
        )

    def test_read_only_cannot_write(self):
        store = SQLite(self.path, read_only=True)
        try:
            with self.assertRaises(Exception):
                remember_node(store, "should fail")
        finally:
            store.close()


class TestOperations(MemoryV2TestCase):
    def test_create_attach_revise(self):
        fact_id = remember_node(self.store, "User loves jazz.")
        association_id = create_association(
            self.store,
            content="User is musical.",
            source_ids=[fact_id],
            confidence=0.7,
        )

        self.assertEqual(
            [
                edge.source_id
                for edge in self.store.list_edges(target_id=association_id)
            ],
            [fact_id],
        )
        self.assertEqual(
            attach_sources(
                self.store, association_id=association_id, source_ids=[fact_id]
            ),
            0,
        )

        updated = revise_association(
            self.store,
            association_id=association_id,
            content="User is very musical.",
            confidence=0.8,
        )
        self.assertEqual(updated.content, "User is very musical.")
        self.assertEqual(updated.confidence, 0.8)

        inspected = inspect_node(self.store, association_id)
        self.assertIsNotNone(inspected)
        self.assertEqual([node["id"] for node in inspected["sources"]], [fact_id])

    def test_imagination_cannot_be_source(self):
        from brain.memory import Node

        self.store.insert_node(
            Node(
                id="img1",
                type="imagination",
                content="Wild guess.",
                created_at="2026-12-07T10:00:00+00:00",
            )
        )

        with self.assertRaises(ValueError):
            create_association(
                self.store,
                content="Bad association.",
                source_ids=["img1"],
                confidence=0.5,
            )

    def test_attach_prevents_cycle(self):
        fact_id = remember_node(self.store, "User loves jazz.")
        first = create_association(
            self.store, content="A.", source_ids=[fact_id], confidence=0.5
        )
        second = create_association(
            self.store, content="B.", source_ids=[first], confidence=0.5
        )

        with self.assertRaises(ValueError):
            attach_sources(self.store, association_id=first, source_ids=[second])

    def test_relation_and_confidence_only_revision(self):
        support = remember_node(self.store, "User drinks espresso every morning.")
        contradict = remember_node(self.store, "User said they hate coffee.")
        association_id = create_association(
            self.store,
            content="User dislikes coffee.",
            source_ids=[support],
            confidence=0.8,
        )

        added = attach_sources(
            self.store,
            association_id=association_id,
            source_ids=[contradict],
            relation="contradicts",
        )
        self.assertEqual(added, 1)

        inspected = inspect_node(self.store, association_id)
        relations = {
            source["id"]: source["relation"] for source in inspected["sources"]
        }
        self.assertEqual(relations[contradict], "contradicts")

        updated = revise_association(
            self.store, association_id=association_id, confidence=0.55
        )
        self.assertEqual(updated.content, "User dislikes coffee.")
        self.assertEqual(updated.confidence, 0.55)
        with self.assertRaises(ValueError):
            attach_sources(
                self.store,
                association_id=association_id,
                source_ids=[support],
                relation="bogus",
            )


class ScriptedModel:
    def __init__(self, decisions):
        self._decisions = list(decisions)

    def decide(self, *, context, budget):
        return self._decisions.pop(0)


class TestDreaming(MemoryV2TestCase):
    def test_scripted_dream_creates_association_and_stops(self):
        fact_id = remember_node(self.store, "User loves jazz.")
        model = ScriptedModel(
            [
                {"action": "search_nodes", "query": "jazz"},
                {
                    "action": "create_association",
                    "content": "User is musical.",
                    "source_ids": [fact_id],
                    "confidence": 0.6,
                },
                {"action": "finish", "reason": "good enough"},
            ]
        )

        report = Dreamer(self.store, model).dream([fact_id])

        self.assertEqual(report["stop_reason"], "good enough")
        self.assertEqual(len(report["created_associations"]), 1)
        self.assertEqual(report["attached_edges"], 1)
        self.assertIn(fact_id, report["discovered_nodes"])

    def test_model_error_keeps_message_roles_alternating(self):
        fact_id = remember_node(self.store, "User loves jazz.")

        class FlakyModel:
            def __init__(self):
                self.calls = 0
                self.roles = None

            def decide(self, *, context, budget):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("temporary")
                self.roles = [message["role"] for message in context.messages]
                return {"action": "finish", "reason": "recovered"}

        model = FlakyModel()
        report = Dreamer(self.store, model).dream([fact_id])

        self.assertEqual(report["stop_reason"], "recovered")
        self.assertEqual(model.roles, ["system", "user", "assistant", "user"])

    def test_hard_stop_at_max_steps(self):
        fact_id = remember_node(self.store, "User loves jazz.")
        model = ScriptedModel([{"action": "search_nodes", "query": "jazz"}] * 5)

        report = Dreamer(self.store, model, max_steps=2).dream([fact_id])

        self.assertEqual(report["stop_reason"], "max_steps")
        self.assertEqual(report["steps"], 2)

    def test_invalid_action_is_fed_back_without_crashing(self):
        fact_id = remember_node(self.store, "User loves jazz.")

        class ObservingModel:
            def __init__(self):
                self.calls = 0
                self.saw_error = False

            def decide(self, *, context, budget):
                self.calls += 1
                if self.calls == 1:
                    return {"action": "bogus_action"}
                self.saw_error = any(
                    '"status": "error"' in message["content"]
                    for message in context.messages
                    if message["role"] == "user"
                )
                return {"action": "finish", "reason": "recovered"}

        model = ObservingModel()
        report = Dreamer(self.store, model).dream([fact_id])

        self.assertTrue(model.saw_error)
        self.assertEqual(report["stop_reason"], "recovered")
        self.assertEqual(report["steps"], 2)

    def test_seed_nodes_start_as_discovered(self):
        fact_id = remember_node(self.store, "User loves jazz.")
        model = ScriptedModel([{"action": "finish", "reason": "done"}])

        report = Dreamer(self.store, model).dream([fact_id])

        self.assertIn(fact_id, report["discovered_nodes"])
        self.assertEqual(report["stop_reason"], "done")

    def test_repeated_identical_action_is_rejected(self):
        fact_id = remember_node(self.store, "User loves jazz.")
        action = {"action": "search_nodes", "query": "jazz"}
        model = ScriptedModel(
            [action, dict(action), {"action": "finish", "reason": "done"}]
        )
        dreamer = Dreamer(self.store, model)

        report = dreamer.dream([fact_id])

        self.assertEqual(report["stop_reason"], "no_progress")
        results = dreamer.last_context.history
        self.assertEqual(results[0].status, "success")
        self.assertEqual(results[1].status, "error")
        self.assertIn("duplicate action", results[1].error or "")


class TestDreamMessages(MemoryV2TestCase):
    def test_system_prompt_combines_ani_core_and_dream_mode(self):
        prompt = build_dream_system_prompt(persona="ANI_CORE_SENTINEL")

        self.assertIn("ANI_CORE_SENTINEL", prompt)
        self.assertIn("Dream Mode", prompt)
        self.assertIn("evidence", prompt.lower())
        self.assertIn("attach_sources", prompt)
        self.assertIn("finish", prompt)
        self.assertIn("revise_association", prompt)
        self.assertIn("Behavioral Inference", prompt)
        self.assertIn("proportional to the evidence", prompt)
        self.assertIn("qualifies", prompt)
        self.assertIn("contradicts", prompt)
        self.assertIn("Epistemic lifecycle", prompt)
        self.assertIn("already inspected evidence", prompt)
        self.assertIn("Never repeat an identical", prompt)

    def test_dream_prompt_uses_dream_mode_file_and_excludes_chat_contract(self):
        core = Path("persona/ani-core.md").read_text(encoding="utf-8").strip()
        dream_mode = Path("persona/dream-mode.md").read_text(encoding="utf-8").strip()

        prompt = build_dream_system_prompt()

        self.assertIn(core, prompt)
        self.assertIn(dream_mode, prompt)
        self.assertNotIn("## Output format (always)", prompt)
        self.assertNotIn("Write only the words Ani says out loud", prompt)

    def test_build_dream_messages_seeds_the_model_with_inspected_nodes(self):
        fact_id = remember_node(self.store, "User avoids phone calls.", topic="anxiety")

        messages = build_dream_messages(
            self.store, [fact_id], persona="ANI_CORE_SENTINEL"
        )

        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("ANI_CORE_SENTINEL", messages[0]["content"])
        self.assertIn(fact_id, messages[1]["content"])
        self.assertIn("User avoids phone calls.", messages[1]["content"])

    def test_parse_dream_action_accepts_fenced_json(self):
        action = parse_dream_action(
            '```json\n{"action": "search_nodes", "arguments": {"query": "jazz"}}\n```'
        )

        self.assertEqual(action.action, "search_nodes")
        self.assertEqual(action.arguments, {"query": "jazz"})

    def test_dream_context_records_action_and_result_messages(self):
        context = DreamContext(
            seed_ids=["f1"],
            messages=[{"role": "system", "content": "core"}],
        )

        context.append_action(
            DreamAction(action="search_nodes", arguments={"query": "jazz"})
        )
        context.append_result(
            ActionResult(
                action="search_nodes",
                status="success",
                result={"nodes": [], "changed": False},
            )
        )

        assistant = json.loads(context.messages[1]["content"])
        user = json.loads(context.messages[2]["content"])
        self.assertEqual(context.messages[1]["role"], "assistant")
        self.assertEqual(assistant["action"], "search_nodes")
        self.assertEqual(context.messages[2]["role"], "user")
        self.assertEqual(user["type"], "action_result")
        self.assertEqual(user["status"], "success")


class TestChatDreamModel(MemoryV2TestCase):
    def test_decide_sends_full_message_context_and_parses_action(self):
        fact_id = remember_node(self.store, "User loves jazz.")
        sent_messages = []

        class FakeResponse:
            def __init__(self, content):
                self.message = type("Msg", (), {"content": content})()

        def fake_chat(**kwargs):
            sent_messages.append(kwargs["messages"])
            if len(sent_messages) == 1:
                return FakeResponse(
                    '{"action": "search_nodes", "arguments": {"query": "jazz"}}'
                )
            return FakeResponse('{"action": "finish", "reason": "done"}')

        model = ChatDreamModel(chat_fn=fake_chat, model="test-model")
        context = DreamContext(
            seed_ids=[fact_id],
            messages=build_dream_messages(
                self.store, [fact_id], persona="ANI_CORE_SENTINEL"
            ),
        )

        action = model.decide(context=context, budget=4)

        self.assertEqual(action.action, "search_nodes")
        self.assertEqual(sent_messages[0][0]["role"], "system")
        self.assertIn("ANI_CORE_SENTINEL", sent_messages[0][0]["content"])
        self.assertIn(fact_id, sent_messages[0][1]["content"])
        self.assertIn("budget", sent_messages[0][-1]["content"].lower())
        self.assertEqual(model.model, "test-model")


if __name__ == "__main__":
    unittest.main()
