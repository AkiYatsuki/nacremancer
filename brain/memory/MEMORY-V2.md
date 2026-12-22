同样适用之前的sqlite实现数据结构. 但是这里的memory分两层:

- 第一层: 是原始的记忆层
	- *fact node*: 来自session history, 由agent loop每次判定重要性要不要写入
		- session:
			- 时间 time
			- 主题 topic(and key words for quick search)
			- with 谁(由relationship的社会属性给出, 可以通过人物作为key来检索)
		- 内容, 由LLM生成, 后续可能给专门的*MEMORY_MODEL*处理记忆
		- 会话续接(chat.py 在 session 结束写入, 下次开始读取最近一条):
			- `topic=session_scene`: 上一 session 结束时的 scene
			- `topic=session_summary`: 上一 session 的 LLM 摘要
			- 一次性的, 用完即扔. 长期总结交给第二层的dreaming
- 第二层: 通过[[dreaming]]总结的记忆, 内容为
	- *association node*: 原始记忆的联系
		- 内容
		- 置信度
	- *imagination node*: 一些不那么可靠的天马行空的想法(目前未知用处, 可能污染上下文)
总体而言, 两层记忆构成[[有向无环图]]. 

## Interface
可以复用legacy中的memory v1的init中的接口. 
## remember()
写fact node. 在[[companion loop]]中由LLM 决定是否调用. 
## recall()
需要修改loop中的唤起机制. 目前loop中是每轮固定调用, 目前延迟没有那么高, 仅fetch 5条. 但是是否需要增加一个llm主动调用的接口. 
- passive recall
- active recall
	- llm意识到missing context, 然后search memory, 由LLM 决定需要fetch的条数, 支持分页. 
```python
recall(
    query: str,
    limit: int = 5,
    cursor: str | None = None,
) -> RecallResult
```
`RecallResult` 包含：
```
nodes
next_cursor
has_more
```

注意：分页是继续浏览同一个搜索结果集，不是每次重新做一次完全不同的搜索。

Passive Recall 和 Active Recall 最好共用底层检索实现，不要养出两个互不相同的检索算法。
