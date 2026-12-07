# Memory system

唯一设计来源: brain/memory/MEMORY.md

职责: 会话级记忆条目的写入与检索。写入由 companion cycle 的 notice 阶段触发
(brain/system_one/notice.py)，memory 不自己判断重要性、不做逐消息抽取。
例外: 会话结束时 chat.py 直接写入 `session_scene` / `session_summary` 两条续接记录，
供下次 session 的提示词使用。

接口 (保持只有两个):

- `Memory.remember(content, *, topic=None, keywords=(), with_whom=None, happened_at=None) -> str`
- `Memory.recall(query="", *, limit=5, with_whom=None, topic=None) -> list[MemoryEntry]`

`recall` 的空 query + `with_whom`/`topic` 返回最近条目（按 `happened_at` 倒序），
是取“最近一条 session 摘要/场景”的路径。

内部: 一张 `memory_entries` 表 + FTS5 + CJK LIKE 回退。没有 embedding、working
state、facts/supersede、reflection/links、消息归档。需要时再加，不要预埋。

依赖方向: 单向。memory 不 import session / relationship / chat；`with_whom` 只是
一个字符串 key，由调用方从 relationship 取，续接记录的写入/读取都在 chat.py。

测试隔离 (强制): 测试必须传显式临时路径，绝不能读写 `data/`。
