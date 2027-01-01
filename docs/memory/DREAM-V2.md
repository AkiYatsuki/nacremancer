# Ani Memory v2：Dreaming

## 1. 设计目标

Dreaming 是一个由 LLM 驱动的探索性认知循环（Exploratory Dream Loop）。

它的任务不是简单地总结新 Fact，而是探索 Memory Graph 中已有的知识，发现联系、形成新的 Association，并重新审视已有的 Association。

Dreaming 需要完成以下工作：

1. 从多个 Fact 创建新的 Association。
    
2. 将孤立的 Fact 连接至已有 Association。
    
3. 将历史 Fact 作为证据连接至新创建的 Association。
    
4. 将已有 Association 组合成更高层次的 Association。
    
5. 为已有 Association 增加新的来源。
    
6. 判断已有 Association 是否需要修订。
    
7. 在没有足够证据或没有有价值的发现时，主动结束探索。
    

### 核心原则

- **LLM 决定探索什么，以及何时主动停止。**
    
- **Python 负责操作执行、数据验证和资源限制。**
    
- **Dreaming 可以探索历史记忆，而不仅仅处理新 Fact。**
    
- **不强制每个 Fact 都必须形成 Association。**
    
- **不允许未经验证的 Imagination 成为正式 Association 的证据。**
    

Dreaming 只属于 Memory 模块内部的认知过程。它的 Actions 不应该暴露给 Ani 普通聊天 Agent。

---

## 2. Memory Graph

第一版只保留三种 Node：

|Node|含义|作用|
|---|---|---|
|Fact|原始记忆|来自对话的观察和事实记录|
|Association|派生记忆|从 Fact 或其他 Association 中形成的总结、联系和认知|
|Imagination|想象性记忆|尚未验证的假设与探索方向|

Dreaming 第一版主要操作 Fact 和 Association。

### 2.1 Association 的来源

Association 可以由以下节点构成：

```
Fact + Fact
    ↓
Association

Fact + Old Association
    ↓
New Association

Old Association + Old Association
    ↓
New Association
```

Association 不仅可以引用 Fact，也可以引用其他 Association。

因此，`source_ids` 必须接受通用 Node ID，而不是只接受 Fact ID。

### 2.2 Edge 方向

统一采用：

```
Source → Target
```

表示 Target 是基于 Source 派生的。

例如：

```
Fact A ──┐
         ├──→ Association C
Fact B ──┘
```

以及：

```
Association C ──┐
                ├──→ Association D
Association E ──┘
```

这样可以自然地构成 DAG（Directed Acyclic Graph）。

### 2.3 Edge 类型

第一版建议只保留两个正式关系：

|Relation|方向|含义|
|---|---|---|
|`derived_from`|Source → Target|Target 基于 Source 派生|
|`superseded_by`|Old → New|旧 Association 被新 Association 取代|

暂时不要把 `supports`、`contradicts`、`inspires` 等语义全部塞进同一套 Edge。

原因是它们描述的不是同一种关系：

- `derived_from` 描述知识来源。
    
- `superseded_by` 描述认知演变。
    
- `supports` 描述证据支持。
    
- `contradicts` 描述逻辑冲突。
    
- `inspires` 描述启发关系。
    

尤其是 `contradicts`，不应该被误认为 DAG 中的派生边。

第一版可以先用 `derived_from` 建立来源关系；重复和矛盾检测作为 Dreaming 的判断结果，不一定需要立即形成正式 Edge。

**所有正式派生边必须满足 DAG 约束。**

---

## 3. 核心写入操作

第一版只需要三个核心操作。

### 3.1 `create_association()`

创建新的 Association，并批量连接来源节点。

```
create_association(
    content: str,
    source_ids: list[NodeID],
    confidence: float,
)
```

例如：

```
create_association(
    content="用户倾向于理解 AI 系统内部可观察的运行机制。",
    source_ids=[
        "fact_001",
        "fact_002",
        "association_003",
    ],
    confidence=0.85,
)
```

对应：

- 使用多个 Fact 创建新 Association。
    
- 使用旧 Fact 创建新 Association。
    
- 使用新 Fact 创建新 Association。
    
- 使用旧 Association 创建更高层 Association。
    
- 使用新旧 Association 组合形成新的 Association。
    

约束：

1. `source_ids` 必须至少包含一个有效节点。
    
2. 来源只能是 Fact 或 Association。
    
3. 不允许 Imagination 作为正式来源。
    
4. 不允许重复来源。
    
5. 创建节点与创建来源边必须在同一个 SQLite transaction 中完成。
    
6. 不允许产生环。
    

这里需要特别注意：

**Association 尚未创建时，不需要先调用** `**associate()**`**。**

`create_association()` 本身就负责创建节点和批量建立来源关系。

不应该让 LLM 先创建空 Association，再逐条补充来源。这只会增加不必要的操作和中间状态。

### 3.2 `attach_sources()`

为已有 Association 增加来源。

```
attach_sources(
    association_id: NodeID,
    source_ids: list[NodeID],
)
```

例如：

```
attach_sources(
    association_id="association_003",
    source_ids=[
        "fact_010",
        "fact_011",
        "association_006",
    ],
)
```

适用于：

- 新 Fact 支持已有 Association。
    
- 历史 Fact 支持已有 Association。
    
- 旧 Association 成为另一已有 Association 的来源。
    

约束：

1. `association_id` 必须指向 Association。
    
2. `source_ids` 只能包含 Fact 或 Association。
    
3. 不允许自引用。
    
4. 不允许重复 Edge。
    
5. 每条新增 Edge 都必须通过 DAG 检查。
    
6. 整批操作使用一个 SQLite transaction。
    

如果某个来源已经存在，应该返回 `already_exists`，而不是重复插入。

注意：

**增加证据不等于修改认知。**

`attach_sources()` 不负责修改 Association 的 content。

如果需要调整 Confidence，应由 LLM 通过单独的认知判断决定。

### 3.3 `revise_association()`

修订已有 Association 的内容和 Confidence。

```
revise_association(
    association_id: NodeID,
    content: str,
    confidence: float,
)
```

适用于：

- 原有总结表达不准确。
    
- 新证据改变了原有判断。
    
- 重新理解了历史记忆，发现旧总结存在错误。
    

需要区分以下情况：

|情况|处理|
|---|---|
|新证据支持原判断|`attach_sources()`|
|原总结表达不准确|`revise_association()`|
|新旧判断存在根本区别|创建新 Association|
|旧判断不再成立|创建新 Association，并建立 `superseded_by`|
|证据不足|不做修改|

例如：

```
Old Association A
       │
       │ superseded_by
       ▼
New Association B
```

对于重大认知变化，不建议直接覆盖旧节点。

保留旧节点及其历史来源，可以让系统理解自己的认知是如何演变的。

不过，第一版不需要复杂的版本管理系统。只需要保留旧节点，并增加一条取代关系即可。

---

## 4. Dream Loop：LLM 驱动的探索循环

Dream Loop 只暴露六种 Action。

|Action|参数|作用|
|---|---|---|
|`search_nodes`|query, types, limit, cursor|搜索历史节点|
|`inspect_node`|node_id|查看节点详情及来源|
|`create_association`|content, source_ids, confidence|创建新 Association|
|`attach_sources`|association_id, source_ids|为已有 Association 添加来源|
|`revise_association`|association_id, content, confidence|修订已有 Association|
|`finish`|reason|主动结束 Dream|

这些 Actions 只在 `dream()` 内部可用。

LLM 不直接操作 SQL，而是提出 Action，由 Python Executor 验证并执行。

### 4.1 Search：自主探索

```
search_nodes(
    query: str,
    types: list[str],
    limit: int = 5,
    cursor: str | None = None,
)
```

第一版允许搜索：

```
types = ["fact", "association"]
```

例如：

```
search_nodes(
    query="用户对 AI 生成代码的态度",
    types=["fact", "association"],
    limit=8,
)
```

检索底层可以与普通 Recall 共用。

但 Dreaming 有额外需求：

- 需要支持搜索历史 Association。
    
- 需要支持分页。
    
- 需要返回节点 ID。
    
- 需要能够进一步检查节点完整内容。
    

搜索结果不应该直接返回所有完整记忆。

建议返回简短摘要：

```
{
    "nodes": [
        {
            "id": "fact_001",
            "type": "fact",
            "summary": "...",
            "created_at": "...",
        }
    ],
    "next_cursor": "...",
}
```

LLM 根据摘要决定是否进一步检查。

### 4.2 Inspect：检查节点

```
inspect_node(
    node_id: NodeID,
)
```

返回：

```
{
    "id": "association_003",
    "type": "association",
    "content": "...",
    "confidence": 0.85,
    "created_at": "...",
    "sources": [...],
    "relations": [...],
}
```

至少需要包含：

- 节点完整内容。
    
- 节点类型。
    
- 创建时间。
    
- Confidence（如果有）。
    
- 来源节点。
    
- 现有关系。
    

对于 Association，尤其需要能够追溯它是由哪些 Fact 和 Association 形成的。

否则 LLM 只能看到一句总结，却不知道它的证据基础。

### 4.3 Create：形成新知识

```
create_association(
    content: str,
    source_ids: list[NodeID],
    confidence: float,
)
```

允许：

```
Fact + Fact → Association

Fact + Old Association → New Association

Old Association + Old Association → New Association
```

不允许：

```
Imagination → Association
```

Association 必须具有正式的 Fact 或 Association 来源。

不需要强制每个 Fact 都连接到 Association。

一个孤立 Fact 可以继续保持孤立状态。

### 4.4 Attach：增加证据

```
attach_sources(
    association_id: NodeID,
    source_ids: list[NodeID],
)
```

允许：

```
Old Fact → Old Association
New Fact → Old Association
Old Association → Old Association
```

一次调用可以批量增加多个 Edge。

如果需要连接一个新 Fact 和一个已有 Association，直接调用一次即可。

如果需要创建一个新 Association，则使用 `create_association()`，不需要预先创建空节点。

### 4.5 Revise：重新理解旧知识

```
revise_association(
    association_id: NodeID,
    content: str,
    confidence: float,
)
```

LLM 不应该因为发现一条新 Fact，就自动修改旧 Association。

它需要先判断：

1. 新 Fact 是否真的构成相关证据？
    
2. 旧 Association 是否存在表达错误？
    
3. 新证据是否改变了原有判断？
    
4. 是否应该保留旧 Association，并创建一个新的认知节点？
    

如果只是增加证据，使用 `attach_sources()`。

如果原判断发生重大变化，创建新的 Association，并标记旧节点被取代。

### 4.6 Imagination：暂时不持久化

Imagination 暂时作为 Dream Loop 内部的临时 Hypothesis。

例如：

```
Hypothesis:

用户可能偏好具有可观察内部机制的 AI 系统。
```

它可以帮助 LLM 指导搜索方向，但不能被当作已成立的知识。

第一版不需要 `create_imagination()`。

将来如果确实需要保存想象性节点，可以增加独立的操作：

```
create_imagination(
    content: str,
    source_ids: list[NodeID],
)
```

但它需要独立的关系语义和检索策略：

- 不参与 Passive Recall。
    
- 不作为正式 Association 的来源。
    
- 不参与普通知识置信度计算。
    
- 不应被其他 Imagination 不断循环引用，形成自我证明。
    

---

## 5. Dream Loop 执行流程

```
              seed_ids
                  │
                  ▼
           Initialize Dream
                  │
                  ▼
           Prepare Context
                  │
                  ▼
           LLM.Decide Action
                  │
          ┌───────┴────────┐
          │                │
       finish          Other Action
          │                │
          ▼                ▼
       Stop Dream     Validate Action
                           │
                           ▼
                     Execute Action
                           │
                           ▼
                     Record Result
                           │
                           ▼
                     Update Context
                           │
                           └──────────┐
                                      │
                               Next LLM Call
```

伪代码：

```
class Dreamer:

    def dream(self, seed_ids):

        state = DreamState(seed_ids)

        context = self.prepare(state)

        while not state.should_stop():

            decision = self.model.decide(
                context=context,
                budget=state.remaining_budget,
            )

            state.record_call()

            if decision.action == "finish":
                state.stop(decision.reason)
                break

            result = self.executor.execute(decision)

            state.record(decision, result)

            context = self.update_context(
                context,
                result,
                state,
            )

        return state.report()
```

这里有一个实现细节：

`model_calls` 应该在调用模型前进行预算检查，并在实际调用后计数。不能等到 Action 执行完才统计，否则模型调用预算可能被突破。

另外，Executor 返回的结果应当包含明确的执行状态：

```
{
    "status": "success",
    "result": {...},
}
```

或者：

```
{
    "status": "error",
    "error": "cycle_detected",
}
```

执行失败不应该让整个 Dream Loop 崩溃。

LLM 应该能够根据失败原因调整策略，或者选择 `finish`。

---

## 6. DreamState

第一版不需要为每次 Dream 建立复杂的持久化任务系统。

使用一个轻量级的运行状态对象即可。

```
@dataclass
class DreamState:

    seed_ids: list[str]

    step_count: int = 0
    model_calls: int = 0

    created_nodes: list[str] = field(default_factory=list)
    created_edges: int = 0
    revised_nodes: list[str] = field(default_factory=list)

    discovered_nodes: set[str] = field(default_factory=set)
    inspected_nodes: set[str] = field(default_factory=set)

    no_progress_count: int = 0

    stop_reason: str | None = None
```

### 6.1 为什么需要 discovered_nodes？

Exploratory Dreaming 可能反复搜索到相同的历史节点。

需要区分：

- 第一次发现的节点。
    
- 已经发现但尚未检查的节点。
    
- 已经检查过的节点。
    

`discovered_nodes` 和 `inspected_nodes` 可以避免 LLM 不断重复探索同一批内容。

它们只需要存在于当前 Dream 的运行状态中，不需要永久保存到 Memory Graph。

### 6.2 No Progress

搜索本身不一定意味着取得进展。

建议将以下行为视为有效进展：

- 发现此前未探索且相关的节点。
    
- 创建了新的 Association。
    
- 为已有 Association 增加了有意义的来源。
    
- 修订了确实存在问题的 Association。
    

以下行为不算进展：

- 重复搜索同一个主题。
    
- 重复检查已经检查过的节点。
    
- 重复尝试创建相同的 Association。
    
- 因为缺乏证据而反复执行失败的写入。
    

连续无进展达到阈值时，应该触发硬性停止。

---

## 7. 停止条件

Dream Loop 有两种停止机制。

### 7.1 LLM 主动停止

LLM 可以随时调用：

```
finish(
    reason="没有发现值得建立的新联系。",
)
```

LLM 应该根据当前探索结果决定是否继续。

不应该要求它必须创建 Association 才能结束。

没有发现有价值的联系，本身就是合理结果。

### 7.2 Python 硬性停止

硬性停止条件由 Python 控制，LLM 不可以覆盖。

第一版可以使用以下初始配置：

|限制|建议初始值|
|---|---|
|最大模型调用次数|12|
|最大 Action 次数|10|
|单次搜索结果|10|
|单次 Dream 新建节点|8|
|单次 Dream 新增 Edge|24|
|连续无进展次数|2|
|单次累计输入上下文|设置独立 Token Budget|

这些数值只是第一版的安全上限，需要通过实际运行数据调整，不是固定标准。

还需要考虑：

1. 单个节点内容过长时的截断。
    
2. 重复 Action 检测。
    
3. 搜索分页不能无限持续。
    
4. 每次写入必须独立通过验证。
    
5. Dream 结束后不能留下半完成的数据库事务。
    

建议将停止逻辑统一放在：

```
state.should_stop()
```

而不是散落在各个 Action 中。

---

## 8. Action Executor：数据安全与完整性

LLM 负责判断语义是否合理，Python 负责判断操作是否合法。

Executor 至少需要验证：

### Node 验证

- Node 是否存在。
    
- Node 类型是否允许。
    
- 是否存在自引用。
    
- 是否存在重复来源。
    

### Graph 验证

- 是否会产生环。
    
- 是否违反 DAG 约束。
    
- Edge 方向是否正确。
    
- 是否违反 Relation 的类型限制。
    

### 写入验证

- Association 是否有合法来源。
    
- Confidence 是否在合法范围内。
    
- Content 是否为空。
    
- 是否超过单次 Dream 的写入预算。
    

### Transaction

`create_association()` 必须保证：

```
BEGIN TRANSACTION

    INSERT Association

    INSERT Source Edges

COMMIT
```

如果任何一步失败：

```
ROLLBACK
```

`attach_sources()` 也应该采用事务，避免批量添加来源时只成功一部分。

另外，Executor 应当返回实际发生的变化，而不是仅返回 `success`。

例如：

```
{
    "status": "success",
    "created_node_id": "association_007",
    "added_edges": 3,
    "skipped_edges": 1,
}
```

这样 DreamState 才能准确统计进展。

---

## 9. DreamReport

一次 Dream 结束后，返回精简的执行报告：

```
@dataclass
class DreamReport:

    created_associations: list[str]
    attached_edges: int
    revised_associations: list[str]

    discovered_nodes: list[str]

    stop_reason: str

    budget_used: dict
```

例如：

```
{
    "created_associations": [
        "association_007"
    ],
    "attached_edges": 3,
    "revised_associations": [],
    "discovered_nodes": [
        "fact_001",
        "fact_002",
        "association_003"
    ],
    "stop_reason": "no_further_connections",
    "budget_used": {
        "model_calls": 5,
        "actions": 4
    }
}
```

不要把完整 LLM 推理过程、所有搜索历史和临时 Hypothesis 永久保存到 Memory Graph。

如果需要调试，可以单独保存精简的 Action Log：

```
search_nodes
inspect_node
create_association
finish
```

记录操作、结果和必要的错误信息即可。

---

## 10. 推荐模块结构

```
memory/
│
├── schema.py
│   ├── Node
│   ├── Edge
│   ├── NodeType
│   └── Relation
│
├── store.py
│   └── SQLite persistence
│
├── operations.py
│   ├── create_association()
│   ├── attach_sources()
│   └── revise_association()
│
├── recall.py
│   ├── search_nodes()
│   └── inspect_node()
│
└── dreaming.py
    ├── Dreamer
    ├── DreamState
    ├── DreamReport
    └── ActionExecutor
```

职责划分：

|模块|负责什么|
|---|---|
|`schema.py`|定义数据结构和关系语义|
|`store.py`|SQLite 读写和事务|
|`operations.py`|Graph 写入操作及完整性约束|
|`recall.py`|节点检索和检查|
|`dreaming.py`|LLM 探索循环和预算管理|

Dreamer 不直接操作 SQL。

Brain 决定什么时候启动 Dreaming，Dreamer 负责内部探索，Memory Store 负责持久化。

---

## 11. 第一版暂不实现的功能

为了避免 Memory v2 又变成一个复杂的框架，以下功能暂时不做：

- Imagination 的正式持久化。
    
- 自动化 Association 聚类。
    
- 复杂的 Association 版本管理。
    
- 完整的 Dream 历史任务系统。
    
- 全图一次性加载。
    
- 自动强制连接所有孤立 Fact。
    
- 多个 Dream 并发修改同一 Graph。
    
- 复杂的矛盾关系推理系统。
    

先让一个 Dream Loop 能够可靠地探索、搜索、检查、创建、连接和修订节点。

---

## 12. 第一版实现顺序

建议按以下顺序开发：

**Phase 1：Graph 基础**

- 定义 Node 和 Edge。
    
- 确定 Edge 方向与 Relation 语义。
    
- 实现 DAG 环检测。
    
- 实现 SQLite Transaction。
    

**Phase 2：三个写入操作**

- `create_association()`
    
- `attach_sources()`
    
- `revise_association()`
    

先写单元测试，不需要接入 LLM。

**Phase 3：探索接口**

- `search_nodes()`
    
- `inspect_node()`
    
- 搜索分页。
    
- 搜索与检查结果的上下文限制。
    

**Phase 4：Dream Loop**

- DreamState。
    
- Action Executor。
    
- LLM Action 决策。
    
- 主动停止。
    
- 硬性停止。
    
- DreamReport。
    

**Phase 5：实际测试**

至少测试以下场景：

1. 两个 Fact 创建一个新 Association。
    
2. 新 Fact 连接已有 Association。
    
3. 两个已有 Association 创建更高层 Association。
    
4. 历史 Fact 连接新 Association。
    
5. 已有 Association 被新 Association 取代。
    
6. 重复 Edge 被正确处理。
    
7. 环检测能够阻止非法写入。
    
8. LLM 没有发现联系时能够主动结束。
    
9. LLM 陷入重复搜索时能够被硬性停止。
    
10. 写入失败时 SQLite 不留下不完整数据。
    

---

## 13. 尚待确认的设计决策

以下问题不应该在没有测试之前过早复杂化。

### A. Confidence 的语义

第一版将 Confidence 定义为：

> LLM 对当前 Association 可靠程度的主观估计，而非经过校准的统计概率。

可以使用 `0.0–1.0`，但不能将 `0.85` 解释成真实的 85% 概率。

未来可以考虑将 Association 的内容可靠性和来源证据强度拆开，但目前没有必要。

### B. Association 修订策略

建议区分：

- 小幅表达修正：原地修订。
    
- 认知发生重大变化：创建新节点，使用 `superseded_by`。
    
- 新证据支持原判断：增加来源，不修改内容。
    

未来如果需要审计历史修改，可以增加轻量级 Action Log，而不是一开始就实现完整版本系统。

### C. Dreaming 的探索策略

第一版不规定固定的探索路径。

Seed 可以来自：

- 新 Fact。
    
- 一组相关 Fact。
    
- 某个已有 Association。
    
- 指定主题。
    
- 用户要求重新审视的旧判断。
    

LLM 可以自主搜索历史 Fact 和 Association，并决定下一步检查什么。

**Dreaming 的价值不是每次都生成一个新节点，而是能够发现原本没有显式建立的知识联系。**