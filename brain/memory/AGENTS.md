# Memory system

唯一设计来源: brain/memory/MEMORY.md

职责: 会话级记忆条目的写入与检索。写入由 companion cycle 的 notice 阶段触发
(brain/system_one/notice.py)，memory 不自己判断重要性、不做逐消息抽取。

接口 (保持只有两个):

- `Memory.remember(content, *, topic=None, keywords=(), with_whom=None, happened_at=None) -> str`
- `Memory.recall(query="", *, limit=5, with_whom=None) -> list[MemoryEntry]`

内部: 一张 `memory_entries` 表 + FTS5 + CJK LIKE 回退。没有 embedding、working
state、facts/supersede、reflection/links、消息归档。需要时再加，不要预埋。

依赖方向: 单向。memory 不 import session / relationship / chat；`with_whom` 只是
一个字符串 key，由调用方从 relationship 取。

测试隔离 (强制): 测试必须传显式临时路径，绝不能读写 `data/`。
