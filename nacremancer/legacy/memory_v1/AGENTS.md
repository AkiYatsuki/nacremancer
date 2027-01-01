# Memory system

唯一设计来源: brain/memory/MEMORY.md

职责: 会话级记忆条目的写入与检索。写入由 companion cycle 的 notice 阶段触发
(brain/system_one/notice.py)，memory 不自己判断重要性、不做逐消息抽取。
例外: 会话结束时 `session/continuity.py` 直接写入 `session_scene` / `session_summary` 两条续接记录，
供下次 session 的提示词使用。

接口 (保持只有两个):

- `Memory.remember(content, *, topic=None, keywords=(), with_whom=None, happened_at=None, experience=None) -> str`
- `Memory.recall(query="", *, limit=5, with_whom=None, topic=None) -> list[MemoryEntry]`

`recall` 的空 query + `with_whom`/`topic` 返回最近条目（按 `happened_at` 倒序），
是取“最近一条 session 摘要/场景”的路径。

内部: 一张 `memory_entries` 表 + FTS5 + CJK LIKE 回退。没有 embedding、working
state、facts/supersede、reflection/links、消息归档。需要时再加，不要预埋。

依赖方向: 单向。memory 不 import session / relationship / runtime；`with_whom` 只是
一个字符串 key，由调用方从 relationship 取，续接记录的写入/读取都在 session/continuity.py。

## Dreaming (v0.1 进行中)

- `brain/memory/dreaming/`: Experience Queue + 手动 Dreaming Run（snapshot → 保守
  Knowledge → 单事务提交 checkpoint/evidence/version）。与 memory 共用同一个 SQLite
  文件，schema 在 `brain/memory/store.py` 统一迁移；dreaming 表不复用 `Memory` 的两个公开接口。
- wake 捕获：`MemoryState` 在 notice/salience 通过时走 `Memory.remember(experience=...)`
  （仅非 ephemeral 的 `Companion.open` 注入 `experience_queue`），记忆与 Experience Event
  在同一 SQLite 事务写入；不要改回两个连接分别写入。
- 探索阶段（#56）：同一轮 run 在保守 Knowledge 之后调用独立 Exploration prompt（更高
  temperature），产出 Association / Hypothesis / Open Question，存入独立表
  （`associations` / `hypotheses` / `open_questions`）；绝不写入 `memory_entries`
  或自动升级为 Knowledge；每条必须可追溯到 snapshot 里的 memory/event ID。
- 验证阶段（#57）：对每个 Hypothesis 主动检索 snapshot 记忆/事件并同时寻找支持与反证，
  默认 3～5 轮反思；受 `ReflectionBudget` 硬限制（轮数、调用数、估算 token、时间）。
  置信度由证据 profile（来源、不同日期、预测验证、反例、独立性）推导，重复证据/
  重复生成不会抬高；无法验证或预算耗尽的假设转为 `open_questions`，仍不写
  `memory_entries`。每轮审计记录在 `verification_rounds`。
- 既有记忆整合（#58）：consolidation prompt 可返回 `memory_changes`（merge/compress/
  reinterpret/revise，必须带 target ids、证据、原因）。置信度 >= 0.8 且未 disputed
  的低风险变更在本 run 事务内自动提交；低置信度或有争议的进入 `memory_change_proposals`
  暂存队列，由 `DreamingStore.list/accept/reject_memory_change` 决定。每次修改写
  `memory_versions`（保留 previous_content 与原因）；merge 的重复记忆标记生命周期为
  `merged`；原始 `experience_events` 永不覆盖。
- Relationship Update Proposal（#61）：Dreaming 只产出中立
  `RelationshipUpdateProposal`（存 `relationship_proposals` 表，`source` 恒为
  `model_proposal`）；不 import `relationship`、不写 Relationship 存储。交付/校验在
  `runtime/relationship_delivery.py`，经 `Relationship.apply_proposal` 接受、拒绝或
  暂存；校验失败完整返回 reasons，提案结果不写回 Memory。
- 调度（#55）：`DreamingScheduler`/`DreamingWorker` 只在严格空闲窗口持续达到配置时长后
  执行 Pending Dream；前台信号（用户消息、模型生成、TTS 播放、活跃交互任务）总是重置
  窗口并推迟运行。定时回退只创建 request，同样受空闲门约束；ephemeral 不启动调度器。
- Core Memory / 版本与回滚（#59）：`DreamingStore.mark_core_memory(kind=user_pinned|ani_proposed|system_protected)`、`propose/accept/reject_core_memory_proposal`；`memory_versions` 保留原始内容/来源/历史；`delete_memory`/`forget_memory` 拒绝核心记忆；`rollback_memory_version`、`rollback_memory_change`、`rollback_run` 只回滚目标且不覆盖 `experience_events`。
- Forgetting（#60）：`ForgettingPolicy` + `apply_forgetting` 按时间衰减和价值竞争把普通 Active 记忆转入 Dormant（不删除原始行），核心记忆受保护；Dormant 可经 `reactivate_memory` 或新证据恢复并被日常 recall 命中；证据在 Dormant 时进入 Evidence Archive，由 `read_evidence_archive` 按需读取，默认不注入 Context；v0.1 不执行不可逆自动删除。
- 崩溃恢复（#62）：`dreaming_runs.stage/attempts` 记录进度；失败/kill 后快照与 pending 事件保持不变、checkpoint 不推进；同 `run_id` 重试幂等，`recover_incomplete_runs` 恢复未完成 Run，不触碰前台 session/summary 记录。
- Longitudinal 评测（#63）：`python scripts/eval_dreaming_longitudinal.py --mode fake|real [--rounds N] [--source-db PATH] [--json]`，脚本与脚本化场景放在 `scripts/`，不污染 `brain/memory/dreaming/`；默认临时 store、不读写 `data/`，验证重要经历保留/新认识/修正旧判断/不重复无效假设/旧问题再激活/来源可追溯；fake 模式用脚本化断言，real/injected 模式使用场景无关断言；`--source-db` 会复制已有记忆库到临时副本后再评测，绝不写源库；`--mode real` 配 `--source-db` 时自动用副本里的现有 Active 记忆生成评测事件（`--from-source` 可强制开启），不再注入 Miso 样例，fake 模式仍保留脚本化场景。
- Subject attribution：Experience Event / snapshot / 长期记忆 / Hypothesis 显式区分 `speaker`、`experiencer`、`actor`、`subject`（`ani` / `user` / null=不确定），不复用 `with_whom`。引号或第一人称不自动决定 experiencer；consolidation/exploration/verification 解析时用证据中的显式归属校验模型声明的 subject，冲突或缺乏证据时不写入/降置信度（见 `brain/memory/attribution.py`）。
- 记忆选择：每次 Dreaming 只把有界、确定性的长期记忆子集放进 snapshot（`selection.py` 的 `select_memories`、`DreamingStore.selected_memory_snapshot`），不把全部记忆塞进 prompt。所有新 Experience Events 仍全量保留；`merged`/`rolled_back` 排除；候选按事件相关性（40%）、重要性（20%）、新鲜度（15%）、置信度（5%）、轮转（20%，基于 `memory_entries.last_dreamed_at` 30 天）打分，核心记忆 +0.5、Dormant -0.05；受条数（默认 50）与 token（默认 1400）上限约束。提交成功后仅本次选中的记忆更新 `last_dreamed_at`，旧记忆因此会轮转重新入选。
- 手动触发：`python -m brain.memory.dreaming [--db ...] [--run-id ...]`。
