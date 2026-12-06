"""Retrieval benchmark: keyword vs semantic recall (MEMORY.md §10 Phase 4, §11).

Run::

    python -m brain.memory.benchmark                    # offline hashing arm
    python -m brain.memory.benchmark --embedder ollama  # real local model

It seeds a realistic Ani-specific set of episodes, then measures paraphrase
recall and the false-memory rate for keyword-only recall and for the optional
semantic side index. The semantic arm is offline-deterministic by default
(:class:`HashingEmbedder`); pass ``--embedder ollama`` to measure a real local
embedding model served by Ollama. The decision recorded in
``docs/memory/retrieval-benchmark.md`` is based on these numbers: no external
embedding dependency is added unless semantic recall beats keyword recall.
"""

import argparse
import os
import tempfile
from pathlib import Path

from brain.memory import Memory
from brain.memory.models import MemoryCandidate
from brain.memory.retrieval import _CJK, HashingEmbedder, OllamaEmbedder

# Each case: a durable episode, a distinctive keyword probe, a paraphrase that
# shares little vocabulary, and an unrelated query that must abstain. Cases mix
# English and Chinese from realistic Ani conversations; the expected episode is
# implicit in ``name`` (the probe/paraphrase must return that episode).
CASES: list[dict[str, str]] = [
    {
        "name": "prefill",
        "memory": "We traced the long prefill delay to cache eviction.",
        "message": "we traced the long prefill delay to cache eviction",
        "keyword": "prefill delay cache",
        "paraphrase": "why did generation feel slow right after startup?",
        "abstain": "quantum lattice gauge boson",
    },
    {
        "name": "rocinante",
        "memory": "The chat model is named Rocinante.",
        "message": "the chat model is named Rocinante",
        "keyword": "Rocinante chat model",
        "paraphrase": "what title did we give the assistant?",
        "abstain": "photosynthesis chlorophyll thylakoid",
    },
    {
        "name": "logic",
        "memory": "The user mainly uses Logic for music.",
        "message": "I mainly use Logic for music",
        "keyword": "Logic music",
        "paraphrase": "which sequencer does the user prefer?",
        "abstain": "volcanic basalt stratigraphy",
    },
    {
        "name": "ableton",
        "memory": "The user switched to Ableton in August.",
        "message": "I switched to Ableton in August",
        "keyword": "Ableton August",
        "paraphrase": "what replaced the earlier music program?",
        "abstain": "mycorrhizal fungal network",
    },
    {
        "name": "persona",
        "memory": "Ani is a goth girlfriend persona.",
        "message": "Ani is a goth girlfriend",
        "keyword": "goth girlfriend persona",
        "paraphrase": "how should the companion sound?",
        "abstain": "tectonic subduction zone",
    },
    {
        "name": "forge",
        "memory": "The project forge was built on weekends.",
        "message": "the project forge was built on weekends",
        "keyword": "forge weekends",
        "paraphrase": "when was the workshop assembled?",
        "abstain": "protein folding ribosome",
    },
    {
        "name": "warmup",
        "memory": "Cache eviction came from per-turn warmup.",
        "message": "cache eviction came from per-turn warmup",
        "keyword": "cache eviction warmup",
        "paraphrase": "what caused the repeated slowdown?",
        "abstain": "binary neutron star merger",
    },
    {
        "name": "voice",
        "memory": "The voice pipeline uses Fish Audio streaming.",
        "message": "the voice pipeline uses Fish Audio streaming",
        "keyword": "Fish Audio streaming",
        "paraphrase": "which speech service speaks the replies?",
        "abstain": "coral reef bleaching",
    },
    {
        "name": "history",
        "memory": "History trimming keeps twelve messages.",
        "message": "history trimming keeps twelve messages",
        "keyword": "history trimming twelve",
        "paraphrase": "how much conversation stays in context?",
        "abstain": "medieval trade guilds",
    },
    {
        "name": "archive",
        "memory": "The memory archive is SQLite with FTS5.",
        "message": "the memory archive is SQLite with FTS5",
        "keyword": "SQLite FTS5 archive",
        "paraphrase": "where are old conversations stored?",
        "abstain": "quantum entanglement decoherence",
    },
    {
        "name": "timing",
        "memory": "We used the stamp helper for timing logs.",
        "message": "we used the stamp helper for timing logs",
        "keyword": "stamp helper timing",
        "paraphrase": "how were the latency numbers printed?",
        "abstain": "glacial moraine sediment",
    },
    {
        "name": "startup",
        "memory": "The first reply suffered cold start prefill.",
        "message": "the first reply suffered cold start prefill",
        "keyword": "cold start prefill",
        "paraphrase": "why was the opening response delayed?",
        "abstain": "photosynthetic pigment absorption",
    },
    {
        "name": "noodles",
        "memory": "The user cooks tomato egg noodles when stressed.",
        "message": "when I am stressed I cook tomato egg noodles",
        "keyword": "tomato egg noodles stressed",
        "paraphrase": "what dish calms the user down?",
        "abstain": "glacier terminus retreat",
    },
    {
        "name": "city",
        "memory": "The user lives in Shanghai near the river.",
        "message": "I live in Shanghai near the river",
        "keyword": "Shanghai river",
        "paraphrase": "where does the user call home?",
        "abstain": "osmotic pressure membrane",
    },
    {
        "name": "cat",
        "memory": "The user's cat is named Mochi.",
        "message": "my cat is named Mochi",
        "keyword": "cat Mochi",
        "paraphrase": "what pet does the user keep?",
        "abstain": "seismic surface waves",
    },
    {
        "name": "sleep",
        "memory": "The user usually sleeps around 2am.",
        "message": "I usually sleep around 2am",
        "keyword": "sleep 2am",
        "paraphrase": "when does the user go to bed?",
        "abstain": "coral polyp symbiosis",
    },
    {
        "name": "job",
        "memory": "The user works as a backend engineer.",
        "message": "I work as a backend engineer",
        "keyword": "backend engineer",
        "paraphrase": "what is the user's profession?",
        "abstain": "tectonic plate boundary",
    },
    {
        "name": "coffee",
        "memory": "The user prefers black coffee without sugar.",
        "message": "I prefer black coffee without sugar",
        "keyword": "black coffee sugar",
        "paraphrase": "how does the user take their morning drink?",
        "abstain": "stellar nucleosynthesis",
    },
    {
        "name": "birthday",
        "memory": "The user's birthday is March 3.",
        "message": "my birthday is March 3",
        "keyword": "birthday March 3",
        "paraphrase": "when was the user born?",
        "abstain": "volcanic ash plume",
    },
    {
        "name": "study",
        "memory": "The user is learning Japanese.",
        "message": "I am learning Japanese",
        "keyword": "learning Japanese",
        "paraphrase": "what foreign language is the user studying?",
        "abstain": "mitochondrial cristae",
    },
    {
        "name": "deploy",
        "memory": "我们通常周五下午发布新版本。",
        "message": "我们通常周五下午发布新版本",
        "keyword": "周五下午发布",
        "paraphrase": "发版一般安排在星期几?",
        "abstain": "海底热液喷口",
    },
    {
        "name": "milk",
        "memory": "用户喝咖啡只加少量牛奶。",
        "message": "我喝咖啡只加少量牛奶",
        "keyword": "咖啡 牛奶",
        "paraphrase": "用户对咖啡的口味是怎样的?",
        "abstain": "板块俯冲带",
    },
    {
        "name": "commute",
        "memory": "用户每天骑自行车通勤。",
        "message": "我每天骑自行车通勤",
        "keyword": "骑自行车通勤",
        "paraphrase": "用户平时怎么去上班?",
        "abstain": "叶绿体光合作用",
    },
    {
        "name": "book",
        "memory": "用户最近在读《三体》。",
        "message": "我最近在读三体",
        "keyword": "最近在读 三体",
        "paraphrase": "用户手头在看什么书?",
        "abstain": "中子星碰撞",
    },
    {
        "name": "hometown",
        "memory": "用户的家乡在成都。",
        "message": "我的家乡在成都",
        "keyword": "家乡 成都",
        "paraphrase": "用户是从哪里来的?",
        "abstain": "冰川沉积物",
    },
    {
        "name": "standup",
        "memory": "团队的周会定在周一上午。",
        "message": "团队的周会定在周一上午",
        "keyword": "周会 周一上午",
        "paraphrase": "团队的例行会议安排在什么时候?",
        "abstain": "珊瑚礁白化",
    },
    {
        "name": "dog",
        "memory": "用户养了一只叫小白的狗。",
        "message": "我养了一只叫小白的狗",
        "keyword": "小白 狗",
        "paraphrase": "用户家里有什么动物?",
        "abstain": "银河系旋臂",
    },
    {
        "name": "anime",
        "memory": "用户喜欢看宫崎骏的动画电影。",
        "message": "我喜欢看宫崎骏的动画电影",
        "keyword": "宫崎骏 动画",
        "paraphrase": "用户偏好哪类影片?",
        "abstain": "蛋白质折叠",
    },
    {
        "name": "editor",
        "memory": "The user edits code in Neovim.",
        "message": "I edit code in Neovim",
        "keyword": "Neovim editor",
        "paraphrase": "which text editor does the user use?",
        "abstain": "ocean thermohaline circulation",
    },
    {
        "name": "rust",
        "memory": "The user's favorite language is Rust.",
        "message": "my favorite language is Rust",
        "keyword": "favorite Rust",
        "paraphrase": "what programming language does the user like most?",
        "abstain": "photovoltaic band gap",
    },
    {
        "name": "gym",
        "memory": "The user goes to the gym on Tuesdays.",
        "message": "I go to the gym on Tuesdays",
        "keyword": "gym Tuesdays",
        "paraphrase": "when does the user work out?",
        "abstain": "metamorphic foliation",
    },
    {
        "name": "concert",
        "memory": "The user saw a jazz concert last spring.",
        "message": "I saw a jazz concert last spring",
        "keyword": "jazz concert spring",
        "paraphrase": "what live music did the user catch?",
        "abstain": "asteroid belt composition",
    },
    {
        "name": "thesis",
        "memory": "The user is writing a thesis on distributed systems.",
        "message": "I am writing a thesis on distributed systems",
        "keyword": "thesis distributed systems",
        "paraphrase": "what research topic is the user working on?",
        "abstain": "coral atoll formation",
    },
    {
        "name": "tea",
        "memory": "The user drinks oolong tea every morning.",
        "message": "I drink oolong tea every morning",
        "keyword": "oolong tea morning",
        "paraphrase": "which tea does the user like?",
        "abstain": "sedimentary rock strata",
    },
    {
        "name": "flight",
        "memory": "The user is flying to Tokyo in July.",
        "message": "I am flying to Tokyo in July",
        "keyword": "flying Tokyo July",
        "paraphrase": "where is the user traveling this summer?",
        "abstain": "enzymatic catalysis",
    },
    {
        "name": "laptop",
        "memory": "The user uses a ThinkPad laptop.",
        "message": "I use a ThinkPad laptop",
        "keyword": "ThinkPad laptop",
        "paraphrase": "what machine does the user work on?",
        "abstain": "tidal locking orbit",
    },
    {
        "name": "piano",
        "memory": "用户小时候学过钢琴。",
        "message": "我小时候学过钢琴",
        "keyword": "小时候 钢琴",
        "paraphrase": "用户会演奏什么乐器?",
        "abstain": "柯伊伯带天体",
    },
    {
        "name": "rain",
        "memory": "用户喜欢下雨天。",
        "message": "我喜欢下雨天",
        "keyword": "喜欢 下雨天",
        "paraphrase": "用户偏好什么样的天气?",
        "abstain": "洋流环流系统",
    },
    {
        "name": "spicy",
        "memory": "用户很能吃辣。",
        "message": "我很能吃辣",
        "keyword": "能吃辣",
        "paraphrase": "用户对辛辣食物的接受度如何?",
        "abstain": "岩浆房结晶",
    },
    {
        "name": "employer",
        "memory": "用户在杭州的一家创业公司工作。",
        "message": "我在杭州的一家创业公司工作",
        "keyword": "杭州 创业公司",
        "paraphrase": "用户的雇主在哪个城市?",
        "abstain": "潮汐锁定轨道",
    },
]


def _seed(memory: Memory) -> dict[str, str]:
    ids: dict[str, str] = {}
    for case in CASES:
        message_id = memory.record_message("bench", "user", case["message"])
        ids[case["name"]] = memory.remember(
            MemoryCandidate(
                kind="episode",
                content=case["memory"],
                source_message_ids=[message_id],
            )
        )
    return ids


def _recall_ids(memory: Memory, query: str, limit: int) -> set[str]:
    return {result.memory.id for result in memory.recall(query, limit)}


def _lang_of(case: dict[str, str]) -> str:
    return "zh" if _CJK.search(case["memory"]) else "en"


def _collect(memory: Memory, ids: dict[str, str], limit: int) -> list[dict]:
    rows: list[dict] = []
    for case in CASES:
        rows.append(
            {
                "lang": _lang_of(case),
                "para": ids[case["name"]]
                in _recall_ids(memory, case["paraphrase"], limit),
                "kw": ids[case["name"]] in _recall_ids(memory, case["keyword"], limit),
                "false": bool(_recall_ids(memory, case["abstain"], limit)),
            }
        )
    return rows


def _rates(rows: list[dict]) -> dict[str, float]:
    total = len(rows)
    if not total:
        return {
            "paraphrase_recall": 0.0,
            "keyword_probe_recall": 0.0,
            "false_memory_rate": 0.0,
        }
    return {
        "paraphrase_recall": sum(row["para"] for row in rows) / total,
        "keyword_probe_recall": sum(row["kw"] for row in rows) / total,
        "false_memory_rate": sum(row["false"] for row in rows) / total,
    }


def _metrics(memory: Memory, ids: dict[str, str], limit: int) -> dict:
    rows = _collect(memory, ids, limit)
    metrics: dict = _rates(rows)
    for lang in ("en", "zh"):
        metrics[lang] = _rates([row for row in rows if row["lang"] == lang])
    return metrics


def _build_embedder(name: str, model: str):
    if name == "hashing":
        return HashingEmbedder()
    if name == "ollama":
        return OllamaEmbedder(model=model)
    raise ValueError(f"unknown embedder {name!r}; choose 'hashing' or 'ollama'")


def run_benchmark(*, embedder=None, limit: int = 3) -> dict:
    """Compare keyword-only and semantic recall on the bundled cases."""
    with tempfile.TemporaryDirectory() as tmp:
        plain = Memory(Path(tmp) / "keyword.sqlite3")
        try:
            keyword = _metrics(plain, _seed(plain), limit)
        finally:
            plain.close()

        if embedder is None:
            semantic = dict(keyword)
            embedder_name = None
            embedder_model = None
        else:
            fused = Memory(Path(tmp) / "semantic.sqlite3", embedder=embedder)
            try:
                fused_ids = _seed(fused)
                fused.rebuild_semantic_index()
                semantic = _metrics(fused, fused_ids, limit)
            finally:
                fused.close()
            embedder_name = type(embedder).__name__
            embedder_model = getattr(embedder, "model", None)

    improved = (
        semantic["paraphrase_recall"] > keyword["paraphrase_recall"]
        and semantic["false_memory_rate"] <= keyword["false_memory_rate"]
    )
    by_language = {
        lang: {
            "keyword_paraphrase_recall": round(keyword[lang]["paraphrase_recall"], 4),
            "semantic_paraphrase_recall": round(semantic[lang]["paraphrase_recall"], 4),
            "keyword_false_memory_rate": round(keyword[lang]["false_memory_rate"], 4),
            "semantic_false_memory_rate": round(semantic[lang]["false_memory_rate"], 4),
        }
        for lang in ("en", "zh")
    }
    return {
        "cases": len(CASES),
        "limit": limit,
        "embedder": embedder_name,
        "embedder_model": embedder_model,
        "keyword_paraphrase_recall": round(keyword["paraphrase_recall"], 4),
        "semantic_paraphrase_recall": round(semantic["paraphrase_recall"], 4),
        "keyword_false_memory_rate": round(keyword["false_memory_rate"], 4),
        "semantic_false_memory_rate": round(semantic["false_memory_rate"], 4),
        "keyword_probe_recall": round(keyword["keyword_probe_recall"], 4),
        "semantic_probe_recall": round(semantic["keyword_probe_recall"], 4),
        "semantic_improved": improved,
        "by_language": by_language,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embedder",
        choices=("hashing", "ollama"),
        default=os.environ.get("ANI_BENCH_EMBEDDER", "hashing"),
        help="semantic arm embedder; 'hashing' is offline-deterministic (default)",
    )
    parser.add_argument(
        "--model",
        default="nomic-embed-text",
        help="Ollama embedding model used when --embedder ollama",
    )
    parser.add_argument("--limit", type=int, default=3, help="recall@k limit")
    args = parser.parse_args(argv)

    embedder = _build_embedder(args.embedder, args.model)
    result = run_benchmark(embedder=embedder, limit=args.limit)
    for key, value in result.items():
        if isinstance(value, dict):
            for lang, metrics in value.items():
                print(f"{key}.{lang}: {metrics}")
        else:
            print(f"{key}: {value}")
    decision = (
        "keep the semantic index enabled by default"
        if result["semantic_improved"]
        else "keep the semantic index optional and off by default"
    )
    print(f"decision: {decision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
