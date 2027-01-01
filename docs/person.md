# Nacremancer: Person Memory & Relationship Migration

## Objective

将现有 Relationship 实现整合进 Person Memory 体系。

目标不是重写 Relationship，而是让每个 Persona 通过自己的 Memory Graph 和 Person Profile，持续维护对用户及其他重要人物的认知。

**核心原则：Relationship State belongs to Person Profile, not a separate memory subsystem.**

## 1. Existing Architecture: Audit First

以下是目前已知的架构信息。实施前必须检查仓库，确认实际实现，不要根据本文件猜测文件名或 API。

### Companion Loop

目前已知的 `Companion.turn` 流程：

```text
trim
  → add user message
  → memory.recall(
        query=user_input,
        limit=5,
        with_whom="subj_user"
    )
  → recalled_context
  → relationship
  → time
  → speaker call
  → add assistant message
  → notice worker (recent 3 turns)
```

重点检查：

- Relationship 在 Companion Loop 中如何加载。
- 是否每轮调用 LLM 判断关系变化。
- 关系数值如何更新与持久化。
- 现有多个关系维度及其具体含义。
- Relationship 如何影响 Prompt。
- 是否存在独立于 Memory 的关系数据库或持久化文件。

### Memory

已知特征：

- SQLite 持久化。
- 当前已知旧数据库路径：`data/memory/ani_memory.sqlite3`。
- Fact Nodes 已经有 `with_whom` 等现有语义。
- Memory Recall 支持按 `with_whom` 过滤。
- Dreaming 已有 Experience Queue 和独立的 Dreaming 机制。
- Dreaming v2 已有 search / inspect / create / attach / revise / finish 等操作概念。
- Memory 使用关联结构，而不是单纯的树形组织。

必须检查现有 Schema、迁移机制、Dreaming Prompt 和 Memory API。

**不要重复实现已有功能。**

## 2. Target Architecture

每个 Persona 独立拥有完整的记忆和人物认知。

目标目录：

```text
data/
└── personas/
    └── ani/
        ├── persona.yaml
        ├── memory.sqlite3
        └── persons/
            ├── subj_user.md
            ├── collaborator_a.md
            └── person_b.md
```

这里：

- `persona.yaml`：私有人格定义。
- `memory.sqlite3`：当前 Persona 的 Fact Nodes、Associations、Dreaming 数据。
- `persons/*.md`：对应人物的浓缩认知和关系状态。

实际迁移旧数据库时必须先备份，确保旧数据完整。

其他 Persona 使用不同目录和数据库，不共享 Person Profiles。

## 3. Person Node

Person Node 是一个长期人物认知对象。

每个人物对应一个 Markdown Profile。

Profile 不预定义 interests、preferences、background 等固定字段。

这些内容由 Dreaming 从现有 Fact Nodes 中总结，采用自由组织的 Markdown。

建议结构：

```markdown
---
person_id: subj_user
type: person
updated_at: ...
relationship:
  # Preserve existing relationship dimensions
---

# Person Profile

## Understanding

## Accumulated Context

## Relationship

## Interaction Guidance
```

注意：

- Relationship 的实际维度和字段必须从现有实现读取。
- 不允许擅自更改关系值算法。
- Interaction Guidance 保留现有行为参考；尚不存在的映射不要自行编造。
- Markdown 是浓缩认知视图，不替代原始 Fact Nodes。

## 4. Person Creation and Lifecycle

创建 Person Node 有两个入口：

1. 用户明确要求记住某个人：创建。
2. Dreaming 根据已有经历判断某个人具有持续的重要性：创建。

不创建 Candidate Person。

不增加独立 Person Classifier。

不增加人物重要性评分系统。

对于尚未创建 Person Node 的人物：

- 保持现有 Fact 语义和 Schema。
- 不添加 `person_mentions` 等专用字段。
- 不因为一次普通人物提及而自动创建长期档案。
- Dreaming 可以在后续发现长期意义时创建 Person Node，并关联已有事实。

创建后：

- Dreaming 按人物归属处理相关 Fact。
- 只更新受到新事实影响的人物 Profile。
- 不重新生成全部人物 Profile。
- 优先复用已有 Association 和 Dreaming 操作。

## 5. Relationship Migration

这是本次任务的重点。

### Preserve Existing Implementation

必须原样保留：

- 当前多维关系模型。
- 每个维度的定义和数值范围。
- 现有关系更新算法。
- 当前关系变化判定逻辑。
- 现有行为参考及 Prompt 语义。

本次迁移不是关系算法重构。

尤其不要为了追求事件驱动而擅自改变现有更新频率。

### Target

将用户的关系状态整合进：

`data/personas/ani/persons/subj_user.md`

要求：

1. 保留当前所有关系维度。
2. 保留现有数值，不重新初始化。
3. 保留现有状态更新时间等必要元数据。
4. Relationship 状态与人物浓缩认知处于同一 Profile。
5. 避免 Profile 和独立 Relationship Storage 长期保存两份互相冲突的状态。
6. 如果需要结构化读写，优先利用现有依赖支持 Markdown YAML Front Matter，不要为此增加不必要的解析框架。

Relationship 计算逻辑可以继续由现有实现负责，但其持久化和读取应逐步归入 Person Profile。

## 6. Prompt Integration (Revised)

### Core Principle

Person Profile is relatively stable and MUST NOT be dynamically reloaded and appended after every user message.

It belongs to the stable prompt prefix.

The implementation should preserve prefix cache reuse.

### Prompt Structure

```text
Stable Prefix:
    System Instructions
    Persona Definition
    Person Profile

Conversation History:
    Previous User / Assistant Messages

Turn-specific Suffix:
    Relevant Memory Recall
    Current Relationship Delta (only when changed)
    Current User Message
```

### Profile Loading

- Load Person Profile when initializing the Persona Instance / Session.
- Keep an in-memory snapshot during the session.
- Do not reread or regenerate Profile during ordinary conversation turns.
- Track Profile revision.
- When Dreaming updates the Profile, refresh the snapshot before the next applicable model request.
- Avoid unnecessary changes to the stable prefix.

### Relationship State

- Relationship State remains persisted in the same Person Profile.
- Preserve the existing Relationship implementation.
- If Relationship State changes during an active session, update the in-memory state.
- If immediate prompt visibility is required, inject only a compact state update into the turn-specific suffix.
- Do not reload or reinject the complete Person Profile.
- Do not repeat unchanged Relationship State every turn unnecessarily.

### Memory Recall

Retain the existing recall mechanism and API.

Relevant recalled memories belong in the dynamic suffix, close to the current user message.

Do not move dynamically changing recall results into the stable prefix.

### Cache Validation

Verify:

1. Stable Profile tokens remain identical across ordinary turns.
2. Different Recall results do not alter the Stable Prefix.
3. Conversation History preserves its incremental ordering.
4. Profile revision changes only invalidate the necessary subsequent cache.
5. Relationship updates do not trigger full Profile reconstruction.
6. Existing Companion behavior remains unchanged.

Do not introduce a new caching subsystem. Reuse the existing model/runtime capabilities.

## 7. Dreaming Integration

尽量复用现有 Dreaming，不建立新的 Person Manager 或 Relationship Worker。

Dreaming 应能够：

- 判断是否需要创建新的 Person Node。
- 将相关 Fact 与已有人物建立 Association。
- 根据新事实更新对应 Profile。
- 归纳稳定的个人特征。
- 修订过时或不准确的 Profile 结论。
- 在没有人物相关变化时跳过对应 Profile。

Profile 变化发生在 Dreaming 或现有关系状态更新时，不要求每轮重新生成。

注意区分：

- Fact Nodes：具体经历和证据。
- Person Profile：长期浓缩认知。
- Relationship State：当前关系状态。

不要将三者合并成一条不断覆盖的记忆。

## 8. Migration Procedure

建议按以下顺序执行。

### Phase 0: Read-only Audit

检查并报告：

- Companion Loop 实际调用链。
- Relationship 模块和当前持久化位置。
- 当前关系维度及其更新方式。
- Memory Schema。
- Recall / Dreaming API。
- 相关测试。
- 旧数据库和数据迁移情况。

先形成现有实现与目标架构的对应表。

### Phase 1: Instance Data Layout

确认当前 Persona 数据目录。

为 Ani 建立：

```text
data/personas/ani/
    persona.yaml
    memory.sqlite3
    persons/
```

迁移现有 SQLite 数据时：

- 先备份。
- 使用事务。
- 保持迁移幂等。
- 检查记录数量和 SQLite integrity_check。
- 保留回滚路径。

不要在这一步重构整个 Memory Schema。

### Phase 2: Relationship Integration

- 读取现有关系状态。
- 将现有多维状态迁移到 `persons/subj_user.md`。
- 保留全部原始数值。
- 验证读取和写入。
- 确保旧存储不再成为第二个独立事实来源。
- 暂时保留原有关系算法及更新频率。

### Phase 3: Person Context

实现最小必要的 Profile 读取和 Prompt Assembly。

优先使用已有 Persona Loader / Memory API / Companion。

不要创建多层 Resolver、Manager、Registry。

目标只是：

```text
Persona
  → Person Profile
  → Relevant Memory Recall
  → Prompt Assembly
```

### Phase 4: Dreaming Integration

在现有 Dreaming 流程中增加必要的人物识别、创建和 Profile 更新能力。

禁止修改现有 Fact Node 语义。

复用已有 create / attach / revise 等操作。

人物 Profile 只在相关事实变化时更新。

### Phase 5: Validation

至少验证：

1. Ani 的历史关系数值没有变化。
2. 原有 Memory Recall 仍然正常。
3. Person Profile 可以正常读写。
4. Profile 和原关系状态没有重复冲突。
5. 两个 Persona 的人物画像和记忆严格隔离。
6. Dreaming 能创建新的 Person Node。
7. Dreaming 能更新指定 Person Profile。
8. 普通 Fact 不需要新增人物专属字段。
9. Prompt 不重复注入旧 Relationship Context。
10. 迁移失败可以回滚。

## 9. Explicit Non-goals

本次不要实现：

- Relationship 算法重构。
- 新的关系数值体系。
- 新的 Person Importance Classifier。
- Candidate Person。
- 新增 Fact Node Schema 字段。
- 独立 Person Manager。
- 全量人物 Profile 刷新。
- 自动软遗忘与硬遗忘机制。
- 新的关系行为映射算法。
- 为多 Persona 重构整个 Companion Runtime。

## 10. Future Plan

以下内容只记录，不在本次迁移中实现：

### A. Relationship Evaluation Optimization

研究能否减少每轮 LLM 关系变化判断。

比较：

- 当前每轮评估。
- 基于 Experience Event 的触发机制。
- 利用 Dreaming 批量更新关系状态。

建立 Token / Latency / Update Accuracy Benchmark。

### B. Relationship Behavior Mapping

研究现有关系维度与实际行为之间的映射。

重点包括：

- 主动性。
- 情感表达程度。
- 自我披露。
- 亲密表达。
- 玩笑与边界。
- 意见表达。
- 情绪回应方式。

### C. Person Lifecycle

设计并实现：

- Active。
- Dormant。
- Reactivation。
- Explicit Hard Deletion。

特别注意硬遗忘时，区分只属于该人物的事实与涉及多个人物的共享事实。

---

## Expected Deliverables

请先提供：

1. 现有架构审计报告。
2. 当前 Relationship 实现与目标 Person Profile 的迁移映射。
3. 最小改造方案。
4. 需要修改的文件清单及理由。

之后再实施迁移。

每个阶段完成后运行测试，并报告实际改动。

**优先保证现有 Ani 不丢失记忆、不重置关系、不改变行为。**

不要为了追求漂亮的新架构，重新实现已经能工作的部分。
