"""Tests for the small Dreaming v2 model-comparison benchmark."""

from __future__ import annotations

import json

from scripts.eval.eval_dreaming_benchmark import (
    CASES,
    ClaudeCliChat,
    OpenAICompatChat,
    build_case_store,
    format_markdown,
    run_benchmark,
)


def _finish_chat(**kwargs):
    class Message:
        content = '{"action": "finish", "reason": "nothing to add"}'

    class Response:
        message = Message()

    return Response()


def test_build_case_store_populates_seed_and_existing_associations():
    case = CASES[0]
    with build_case_store(case) as (store, seed_ids, existing_ids):
        assert len(seed_ids) == len(case["seed_facts"])
        assert len(existing_ids) == len(case["existing_associations"])

        for seed_id in seed_ids:
            assert store.get_node(seed_id) is not None
        for association_id in existing_ids:
            node = store.get_node(association_id)
            assert node is not None
            assert node.type == "association"


def test_run_benchmark_with_finishing_model_is_readable():
    report = run_benchmark(
        models=["fake-a"],
        cases=CASES[:1],
        chat_fn=_finish_chat,
        runs=1,
        max_steps=3,
    )

    assert report["models"][0]["model"] == "fake-a"
    result = report["models"][0]["cases"][0]
    assert result["report"]["stop_reason"] == "nothing to add"
    assert result["metrics"]["error_actions"] == 0
    text = format_markdown(report)
    assert "Dreaming Benchmark" in text
    assert "fake-a" in text


def test_fake_model_case_checks_expose_all_four_dimensions():
    report = run_benchmark(
        models=["fake-a", "fake-b"],
        cases=CASES,
        chat_fn=_finish_chat,
        runs=1,
        max_steps=3,
    )

    dimensions = {
        "reasoning_quality",
        "association_consistency",
        "cognitive_principles",
        "respects_history",
    }
    for model in report["models"]:
        assert dimensions <= set(model["dimension_scores"])
        assert model["dimension_scores"]["respects_history"] == 1.0


def test_claude_cli_chat_passes_ani_system_prompt_and_history():
    captured = {}

    class Completed:
        returncode = 0
        stdout = '{"action": "finish", "reason": "done"}'
        stderr = ""

    def fake_run(cmd, *, input, capture_output, text, timeout, env=None):
        captured["cmd"] = cmd
        captured["input"] = input
        return Completed()

    chat = ClaudeCliChat(model="deepseek-v4-pro", run_fn=fake_run)
    response = chat(
        model="ignored-by-adapter",
        messages=[
            {"role": "system", "content": "NACRE_CORE_SENTINEL"},
            {"role": "user", "content": "seed user message"},
            {"role": "assistant", "content": '{"action": "search_nodes"}'},
            {"role": "user", "content": '{"type": "action_result"}'},
        ],
        options={"temperature": 0.2},
    )

    assert "--system-prompt" in captured["cmd"]
    system_index = captured["cmd"].index("--system-prompt")
    assert captured["cmd"][system_index + 1] == "NACRE_CORE_SENTINEL"
    assert "--tools" in captured["cmd"]
    assert "" in captured["cmd"]
    assert "seed user message" in captured["input"]
    assert '{"type": "action_result"}' in captured["input"]
    assert response.message.content.startswith('{"action": "finish"')


def test_openai_compat_chat_posts_messages_and_parses_content():
    captured = {}

    def fake_urlopen(request, timeout=None):
        captured["url"] = request.full_url
        captured["headers"] = dict(request.header_items())
        captured["body"] = json.loads(request.data.decode("utf-8"))

        class Context:
            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def read(self):
                return json.dumps(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": (
                                        '{"action": "finish", "reason": "done"}'
                                    )
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 3},
                    }
                ).encode("utf-8")

        return Context()

    chat = OpenAICompatChat(
        base_url="https://example.test/v1",
        api_key="test-key",
        model="deepseek-ai/DeepSeek-V4.1-Flash",
        urlopen_fn=fake_urlopen,
    )
    response = chat(
        model="ignored",
        messages=[{"role": "user", "content": "hello"}],
        options={"temperature": 0.2, "num_predict": 123},
    )

    assert captured["url"] == "https://example.test/v1/chat/completions"
    assert captured["body"]["model"] == "deepseek-ai/DeepSeek-V4.1-Flash"
    assert captured["body"]["messages"] == [{"role": "user", "content": "hello"}]
    assert captured["body"]["max_tokens"] == 123
    assert captured["body"]["temperature"] == 0.2
    assert response.message.content == '{"action": "finish", "reason": "done"}'
    assert response.usage["prompt_tokens"] == 10
