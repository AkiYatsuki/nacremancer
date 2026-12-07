This is a refined memory implementation. The original initialized memory system is now in memory/archive/MEMORY.md

# Lightweight first

Do not try to record everything in memory. Instead, record what is important to Ani. This can be achieved by the [[companion cycle]], there is a stage when ani notices something and updates the current understandings and states.

# What is in this module

This module only provide the essential functions. The memory itself is in data/memory, as SQLite.

# Interfaces

Do not make it complicated. Make it simple and easy to use:

- Write new memory entries
- Search in memory(已实现Episodic Recall)


# Entries

- session:
  - 时间 time
  - 主题 topic(and key words for quick search)
  - with 谁(由relationship的社会属性给出, 可以通过人物作为key来检索)
- 内容, 由LLM生成, 后续可能给专门的*MEMORY_MODEL*处理记忆

