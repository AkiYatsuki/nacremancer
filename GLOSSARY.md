# Nacremancer

一个可插拔人格的伴侣运行时：User 与同一个 Persona 的对话、长期记忆、关系模型、会话续接与梦循环都围绕可替换的 Persona 档案工作。

## Language

**Persona**:
用户提供的角色档案：身份、性格、输出契约与独立的长期状态目录。
_Avoid_: Character, bot, agent

**Companion**:
一次真实会话的运行时组合：持有 Persona 当前的 Session、Memory、Relationship、Speaker 与 NoticeWorker。
_Avoid_: Engine, runtime service

**Session**:
一次从打开到关闭的对话；拥有有界的消息窗口与不裁剪的 transcript。
_Avoid_: Conversation record, chat history

**Scene**:
Persona 此刻对“正在发生什么”的客观快照，供 System One 的感知与 notice 读取。
_Avoid_: Mood, context

**Memory**:
Persona 对过去的长期记录：fact 节点、association 节点与 topic 注册表，由 recall 读出、由 dreaming 整理。
_Avoid_: Database, notes

**Dreaming**:
会话结束后用推理模型在 Memory 上建立或修订 association 的后台过程。
_Avoid_: Consolidation job, summarization

**Person Profile**:
Persona 对某个人的唯一长期档案文件（`persons/<subject>.md`），承载结构化关系状态与自由文本理解。
_Avoid_: Contact, user record, relationship row

**Relationship**:
Persona 对某个 Subject 的关系状态：主观维度、关系类型评估、他方态度估计与 append-only 变更历史。
_Avoid_: Relationship DB, contact relation

**Subject**:
Relationship 中可被指向的参与方（human 或 agent），通过平台别名解析，不由显示名合并。
_Avoid_: User, contact, account

**Relationship Proposal**:
模型对关系变化的结构化提议；由 Relationship 校验并提交，模型从不直接写存储。
_Avoid_: Relationship update, extraction result

**System One**:
对当前对话做快速感知与状态更新的低延迟侧路：Feeling 分析、Scene 更新、Memory 与 Relationship 写入。
_Avoid_: Fast model, side job

**Notice**:
System One 在回合结束后决定是否更新 Scene / Memory / Relationship 的一轮后台处理。
_Avoid_: Post-processing, extraction pass

**Feeling**:
System One 对一句 Persona 回复给出的情绪与表达方式标签。
_Avoid_: Emotion, tone

**Language**:
面向模型的文本层：LLM 流、输出守卫与句子切分。
_Avoid_: Brain, LLM client

**Voice**:
把 Persona 的文本回复经过 Feeling 标签、TTS 与单路播放变成声音的层。
_Avoid_: Audio service, TTS
