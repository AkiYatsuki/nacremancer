# Memory system

唯一设计来源: brain/memory/MEMORY.md (v0.1, Phase 0-4)
实现顺序: Phase 0 (archive) 先跑通，不要一次全做。
接口: MEMORY.md §9 `class Memory`, 模块布局 §9 的 brain/memory/*.py 与 tests/test_memory_*.py
依赖方向: session -> memory, 单向。memory 只读 Session, 不反向 import。
不要建 Agent / Manager / Router (MEMORY.md L502)。
