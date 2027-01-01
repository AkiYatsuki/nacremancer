"""Smoke tests for the minimal memory v2 graph skeleton."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from nacremancer.memory import (
    ActionResult,
    ChatDreamModel,
    DreamAction,
    DreamContext,
    Dreamer,
    SQLite,
    attach_sources,
    build_dream_messages,
    build_dream_system_prompt,
    create_association,
    dream_facts,
    fact_seed_ids,
    inspect_node,
    list_topics,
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
        self.assertEqual(node.topic.display, "music")
        self.assertEqual(node.topic_id, self.store.get_topic(node.topic_id).id)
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
        from nacremancer.memory import Node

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
            topic="🎵 music",
        )
        self.assertEqual(self.store.get_node(association_id).topic.display, "🎵 music")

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
        from nacremancer.memory import Node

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


class TestTopics(MemoryV2TestCase):
    def test_association_reuses_existing_topic_across_emoji_variation(self):
        fact_id = remember_node(self.store, "User loves jazz.", topic="🎸 Music")
        association_id = create_association(
            self.store,
            content="User is musical.",
            source_ids=[fact_id],
            confidence=0.7,
            topic="🎵 music",
        )

        self.assertEqual(
            self.store.get_node(association_id).topic.display,
            "🎸 Music",
        )

    def test_association_can_create_a_new_topic(self):
        fact_id = remember_node(self.store, "User loves jazz.", topic="music")
        association_id = create_association(
            self.store,
            content="User is musical.",
            source_ids=[fact_id],
            confidence=0.7,
            topic="🎨 creativity",
        )

        self.assertEqual(
            self.store.get_node(association_id).topic.display,
            "🎨 creativity",
        )

    def test_cross_domain_association_keeps_abstract_topic(self):
        music_id = remember_node(self.store, "User plays guitar.", topic="🎸 music")
        code_id = remember_node(self.store, "User writes Python.", topic="💻 coding")
        association_id = create_association(
            self.store,
            content="User expresses structure and rhythm in both hobbies.",
            source_ids=[music_id, code_id],
            confidence=0.6,
            topic="🎨 creativity",
        )

        topic = self.store.get_node(association_id).topic
        self.assertEqual(topic.display, "🎨 creativity")
        self.assertNotIn(topic.name, {"music", "coding"})

    def test_invalid_topic_is_dropped(self):
        fact_id = remember_node(
            self.store,
            "User loves jazz.",
            topic=123,  # type: ignore[arg-type]
        )
        association_id = create_association(
            self.store,
            content="User is musical.",
            source_ids=[fact_id],
            confidence=0.5,
            topic="   ",
        )

        self.assertIsNone(self.store.get_node(fact_id).topic)
        self.assertIsNone(self.store.get_node(fact_id).topic_id)
        self.assertIsNone(self.store.get_node(association_id).topic)
        self.assertIsNone(self.store.get_node(association_id).topic_id)

    def test_high_similarity_topic_is_reused(self):
        fact_id = remember_node(
            self.store,
            "User is interested in MBTI.",
            topic="Personality types and MBTI",
        )
        association_id = create_association(
            self.store,
            content="User explores their personality type.",
            source_ids=[fact_id],
            confidence=0.6,
            topic="MBTI personality types, self-identification",
        )

        self.assertEqual(
            self.store.get_node(association_id).topic.display,
            "Personality types and MBTI",
        )

    def test_continuity_topics_are_not_topic_candidates(self):
        remember_node(self.store, "Scene text.", topic="session_scene")
        remember_node(self.store, "Summary text.", topic="session_summary")
        remember_node(self.store, "User loves jazz.", topic="🎸 Music")

        self.assertEqual(
            [topic.display for topic in list_topics(self.store)],
            ["🎸 Music"],
        )

        remembered = remember_node(self.store, "Scene text.", topic="session_scene")
        self.assertEqual(self.store.get_node(remembered).topic.name, "session_scene")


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
                    "topic": "🎵 music",
                    "source_ids": [fact_id],
                    "confidence": 0.6,
                },
                {"action": "finish", "reason": "good enough"},
            ]
        )

        report = Dreamer(self.store, model).dream([fact_id])

        self.assertEqual(report["stop_reason"], "good enough")
        self.assertEqual(len(report["created_associations"]), 1)
        created = self.store.get_node(report["created_associations"][0])
        self.assertEqual(created.topic.display, "🎵 music")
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
        prompt = build_dream_system_prompt(persona="NACRE_CORE_SENTINEL")

        self.assertIn("NACRE_CORE_SENTINEL", prompt)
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
        self.assertIn("prefixed with one fitting emoji", prompt)
        self.assertIn('"topic": "🎵 music"', prompt)

    def test_dream_create_association_reuses_existing_topic(self):
        fact_id = remember_node(self.store, "User loves jazz.", topic="🎸 Music")
        model = ScriptedModel(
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

        report = Dreamer(self.store, model).dream([fact_id])

        created = self.store.get_node(report["created_associations"][0])
        self.assertEqual(created.topic.display, "🎸 Music")

    def test_dream_prompt_uses_dream_mode_file_and_excludes_chat_contract(self):
        core = Path("personas/example/core.md").read_text(encoding="utf-8").strip()
        dream_mode = Path("prompts/dream-mode.md").read_text(encoding="utf-8").strip()
        dream_mode = dream_mode.replace("{name}", "Nova")

        prompt = build_dream_system_prompt()

        self.assertIn(core, prompt)
        self.assertIn(dream_mode, prompt)
        self.assertNotIn("## Output format (always)", prompt)
        self.assertNotIn("says out loud", prompt)

    def test_build_dream_messages_seeds_the_model_with_inspected_nodes(self):
        fact_id = remember_node(self.store, "User avoids phone calls.", topic="anxiety")

        messages = build_dream_messages(
            self.store, [fact_id], persona="NACRE_CORE_SENTINEL"
        )

        self.assertEqual([m["role"] for m in messages], ["system", "user"])
        self.assertIn("NACRE_CORE_SENTINEL", messages[0]["content"])
        self.assertIn(fact_id, messages[1]["content"])
        self.assertIn("User avoids phone calls.", messages[1]["content"])

    def test_build_dream_messages_lists_existing_topic_candidates(self):
        fact_id = remember_node(self.store, "User loves jazz.", topic="🎸 Music")
        remember_node(self.store, "User adopted a cat.", topic="🐾 Pets")
        remember_node(self.store, "Scene text.", topic="session_scene")

        messages = build_dream_messages(self.store, [fact_id])

        user_content = messages[1]["content"]
        self.assertIn("Existing topics", user_content)
        self.assertIn("🐾 Pets", user_content)
        self.assertNotIn("session_scene", user_content)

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


class _RecordingModel:
    def __init__(self, decisions):
        self._decisions = list(decisions)
        self.calls = 0

    def decide(self, *, context, budget):
        self.calls += 1
        return self._decisions.pop(0)


class TestDreamSession(MemoryV2TestCase):
    def test_fact_seed_ids_filters_since_and_continuity(self):
        old = remember_node(
            self.store,
            "Old jazz fact.",
            topic="🎸 Music",
            now="2026-12-25T00:00:00+00:00",
        )
        new = remember_node(
            self.store,
            "New jazz fact.",
            topic="🎸 Music",
            now="2026-12-25T02:00:00+00:00",
        )
        remember_node(
            self.store,
            "Scene text.",
            topic="session_scene",
            now="2026-12-25T03:00:00+00:00",
        )

        ids = fact_seed_ids(
            self.path, since=datetime(2026, 12, 25, 1, 0, tzinfo=timezone.utc)
        )

        self.assertIn(new, ids)
        self.assertNotIn(old, ids)
        self.assertEqual(len(ids), 1)

    def test_dream_facts_reuses_model_and_logs_timeline(self):
        first = remember_node(
            self.store,
            "User loves jazz.",
            topic="🎸 Music",
            now="2026-12-25T01:00:00+00:00",
        )
        second = remember_node(
            self.store,
            "User plays guitar.",
            topic="🎸 Music",
            now="2026-12-25T01:05:00+00:00",
        )
        model = _RecordingModel(
            [
                {
                    "action": "create_association",
                    "content": "User is musical.",
                    "topic": "🎵 music",
                    "source_ids": [first],
                    "confidence": 0.6,
                },
                {"action": "finish", "reason": "batch1"},
                {
                    "action": "create_association",
                    "content": "User practices guitar.",
                    "topic": "🎵 music",
                    "source_ids": [second],
                    "confidence": 0.6,
                },
                {"action": "finish", "reason": "batch2"},
            ]
        )

        with self.assertLogs("nacremancer.memory.dreaming", level="DEBUG") as logs:
            reports = dream_facts(
                self.path,
                model=model,
                since=datetime(2026, 12, 25, 0, 30, tzinfo=timezone.utc),
                batch=1,
            )

        self.assertEqual(len(reports), 2)
        self.assertEqual(model.calls, 4)
        self.assertEqual([len(r["created_associations"]) for r in reports], [1, 1])
        created = self.store.get_node(reports[0]["created_associations"][0])
        self.assertEqual(created.topic.display, "🎸 Music")
        text = "\n".join(logs.output)
        self.assertIn("dream | session | start", text)
        self.assertIn("dream | start", text)
        self.assertIn("dream | step 1 | action", text)
        self.assertIn("dream | session | batch 1/2 | done", text)
        self.assertIn("dream | session | complete", text)
        self.assertIn("elapsed=", text)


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
                self.store, [fact_id], persona="NACRE_CORE_SENTINEL"
            ),
        )

        action = model.decide(context=context, budget=4)

        self.assertEqual(action.action, "search_nodes")
        self.assertEqual(sent_messages[0][0]["role"], "system")
        self.assertIn("NACRE_CORE_SENTINEL", sent_messages[0][0]["content"])
        self.assertIn(fact_id, sent_messages[0][1]["content"])
        self.assertIn("budget", sent_messages[0][-1]["content"].lower())
        self.assertEqual(model.model, "test-model")


if __name__ == "__main__":
    unittest.main()
