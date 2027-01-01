# Companion 模块地图

`chat.py` 只保留最简单的 runtime loop；装配、一回合编排与生命周期在
`runtime.companion.Companion`；其余职责各自归位、可独立测试。
前置阅读：`docs/architecture/companion-pipeline.md`（turn invariant、线程归属、测量结论）。

## 为什么需要 `Companion`（不是只为让 `chat.py` 可 import）

`Companion` 是三件事的合一：

1. **Composition root**：选哪个 store、哪个 TTS client、哪个 notice 超参、开不开模型预热，
   全部集中在一个构造点。升级模型/替换后端/注入 fake 只改这里。
2. **生命周期 owner**：`open()` 建资源，`close()` 按固定顺序释放
   （播放器 → notice drain → boundary review → 续接写入）；随后 `dream()` 触发一次
   session-end dreaming（ephemeral 跳过，best-effort）。这个顺序是领域规则。
3. **一回合的 use case**（`turn`）：`trim → add_user → 建记录 → prompt → speak →
add_assistant → notice.submit`。`chat.py` 的 `input()` 循环只是驱动者；换语音输入/Web
   不影响它。

可被测试 import 是副产品：根因是 import 时副作用被移进了 `open()`。

### FP 定位：action（imperative shell）

| 类别        | 本项目例子                                                                                                                                               |
| ----------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| calculation | `guard_sentence` / `classify` / `sanitize` / `strip_actions`、`inject_recall`、`inject_relationship_context`、`build_opening_seed`、`Context.from_turns` |
| data        | `GuardedSentence`、`NoticeJob`、`PreviousSession`、`SceneContext`、prompt `messages`                                                                     |
| action      | `Companion` 全部方法、`Speaker`、`NoticeWorker`、`continuity.load/save`                                                                                  |

`Companion` 只做 action 编排，不承载业务判断（清洗、解析、渲染规则留在纯函数里）。
`Speaker` / `NoticeWorker` 是注入的端口。防退化约束：下层模块绝不 import
`runtime.companion`；`self` 上不挂新状态袋；`turn()` 保持一串平铺调用。

## 全仓库地图

```
chat.py                               入口：input loop + main()，~40 行
nacremancer/runtime/__init__.py                   导出 Companion
nacremancer/runtime/companion.py                  Companion：装配 + 一回合（turn）编排 + 生命周期
nacremancer/voice/reply.py                        Speaker：LLM 流 → 守卫 → TTS → 播放，一轮回复
nacremancer/system_one/notice_worker.py     NoticeWorker：后台 notice 队列 + 线程 + 让位 gate
nacremancer/memory/dreaming.py              Dreamer loop / dream / dream_facts / seed helpers
nacremancer/memory/dream_client.py          dream 模型 transport + build_dream_model
nacremancer/session/continuity.py                 会话续接：load / save（scene + summary）
nacremancer/language/output_guard.py        + GuardedSentence / strip_actions / guard_sentence
nacremancer/session/session.py                    + turns property
──────────────────────── 其他模块不变 ────────────────────────
nacremancer/nacremancer/voice/playback.py                     PlaybackWorker（单 ffplay，按序）
nacremancer/voice/fish_audio/…                    stream_with_retry、tag_formatting
nacremancer/system_one/notice.py            Context / notice() / State
nacremancer/system_one/feel.py              analyze()
nacremancer/memory/…                        Memory / inject_recall
nacremancer/relationship/…                        Relationship / render
nacremancer/session/opening.py, scene.py, summary.py
```

旧 `runtime.py` demo 已删除；`runtime` 现在是包。

模块依赖方向（无环）：

```mermaid
flowchart TD
    chat["chat.py"] --> companion["nacremancer/runtime/companion.py"]
    companion --> speaker["nacremancer/voice/reply.py"]
    companion --> worker["nacremancer/system_one/notice_worker.py"]
    companion --> continuity["nacremancer/session/continuity.py"]
    companion --> notice["nacremancer/system_one/notice.py"]
    companion --> memory["nacremancer/memory"]
    companion --> relationship["relationship"]
    companion --> opening["nacremancer/session/opening.py"]
    speaker --> guard["nacremancer/language/output_guard.py"]
    speaker --> playback["nacremancer/nacremancer/voice/playback.py"]
    speaker --> feel["nacremancer/system_one/feel.py"]
    speaker --> tts["nacremancer/voice/fish_audio"]
    worker --> notice
    continuity --> memory
    continuity --> session["nacremancer/session/session.py"]
    continuity --> summary["nacremancer/session/summary.py"]
```

规则：

- `chat.py` 只依赖 `runtime`、`debug_log`、`sys`。
- `nacremancer/voice/reply.py` 不碰 `Memory` / `Relationship` / `Session`：只收 `messages` + `scene` 描述，返回文本。
- `notice_worker.py` 不碰 `Session` / `Memory` / `Relationship`：只收冻结的 turns，通过注入的
  `run(job, before_lane)` 回调执行。
- `continuity.py` 是唯一写 `session_scene` / `session_summary` 两个 topic 的地方。
- 所有模块 **import 时零副作用**（不建 DB、不建 client、不预热、不读 `data/`）。副作用只在
  `Companion.open()` / `main()` 里发生。

## 各模块接口

### `chat.py`

```python
def companion_loop(companion: Companion) -> None: ...  # input() → companion.turn()；EOF 退出
def main(argv=None) -> None: ...  # configure_debug → Companion.open → opening/loop → close → dream
```

### `nacremancer/runtime/companion.py`

```python
class Companion:
    def __init__(self, *, session, memory, relationship, speaker, worker,
                 target_id=USER_SUBJECT_ID, owner_id=OWNER_SUBJECT_ID,
                 notice_rounds=NOTICE_ROUNDS, ephemeral=False): ...
    @classmethod
    def open(cls, *, ephemeral=None) -> "Companion": ...  # 真实 stores/client/预热/worker.start()
    def opening(self) -> None: ...         # 首句：relationship context → speak → add_assistant
    def turn(self, user_input: str) -> None: ...
        # trim → add_user → ensure_record → prompt(recall+relationship) →
        # speak → add_assistant → worker.submit(session.context(rounds))
    def close(self) -> None: ...           # speaker.close → worker.stop → boundary → continuity.save
    def dream(self) -> list[dict]: ...     # session-end dreaming；ephemeral 跳过；失败仅记日志
```

模块级辅助：`period_for(hour)`、`_prompt_with_recall`、`_with_relationship_context`、
`build_notice_context`、`make_notice_runner`、`_warmup_chat_model`、`_open_memory`、
`_open_relationship`、`ephemeral_session_enabled`。

### 临时会话模式

`NACRE_MEMORY_WRITE=0`（或 `chat.py --ephemeral` / `Companion.open(ephemeral=True)` /
直接构造 `Companion(ephemeral=True)`）把本次会话当作临时的：仍读取已有 memory 与
relationship 渲染进 prompt，但所有长期写入都不发生：notice 不传 memory/relationship
（跳过 `MemoryState` 与 `RelationshipState`，保留内存态 `SessionState`），首轮不建
relationship record，`close()` 不跑 session boundary、不写 `session_scene`/`session_summary`，
`dream()` 也直接跳过。
测试仍按硬规则使用临时路径注入；真实模型手测用这个模式，避免污染 `data/`。

### `nacremancer/voice/reply.py`

```python
class Speaker:
    def __init__(self, *, playback, client,
                 on_generate_start=None, on_generate_end=None,
                 max_resumes=MAX_TTS_RESUMES): ...
    def speak(self, messages: list[dict], scene: str) -> str: ...
    def close(self) -> None: ...
```

保持不变的设计：

- `produce` 线程：`stream_sentences(iter_without_context_blocks(stream_tokens(msgs)))`，
  `finally: producer_done.set(); text_q.put(None); on_generate_end()`；开头 `on_generate_start()`。
- `_tts_lock` 实例级（同一 FishAudio client 不可并发流）；`synthesize` 线程 + 重连循环
  （`MAX_TTS_RESUMES=4`、`auto_flush=False`、keepalive、`producer_done && text_q.empty()` 才退出）。
- `playback.open_turn(on_first=..., on_done=...)`、`audio_q.put(None)`；`speak` 等 `producer.join()`
  后返回 `"".join(texts).strip()`。
- timing `_stamp` 标签逐字保留。
- 通知让位通过构造参数接线：`on_generate_start=worker.generation_started`、
  `on_generate_end=worker.generation_finished`。

### `nacremancer/language/output_guard.py`（新增）

```python
@dataclass(frozen=True)
class GuardedSentence:
    kind: Literal["reject", "silent", "speak"]
    text: str    # 进历史的文本
    said: str    # 送 TTS 的文本（speak 时；之后可能为空）

def strip_actions(sentence: str) -> str: ...
def guard_sentence(sentence: str) -> GuardedSentence: ...
```

### `nacremancer/system_one/notice_worker.py`

```python
@dataclass(frozen=True)
class NoticeJob:
    new_turn: tuple[dict, ...] = ()     # 本轮 user + reply（提取目标）
    history: tuple[dict, ...] = ()      # 之前的对话（仅上下文）
    session_id: str | None = None
    turn_id: int | None = None
    with_whom: str | None = None

class NoticeWorker:
    def __init__(self, run, *, max_workers=NOTICE_MAX_WORKERS): ...
    @property
    def chat_idle(self) -> threading.Event: ...
    def generation_started(self) -> None: ...   # chat_idle.clear()
    def generation_finished(self) -> None: ...  # chat_idle.set()
    def start(self) -> None: ...
    def submit(self, new_turn, *, history=(), session_id=None, turn_id=None,
               with_whom=None) -> None: ...    # 主线程冻结所有 turn dict
    def stop(self) -> None: ...                 # draining → put(None) → join
```

`run(job, before_lane)`：`before_lane` 在 draining 时跳过 gate，否则 `chat_idle.wait()`。
worker 线程串行消费，异常只记 debug 不打断循环。关机先 drain，最后一条 turn 必须落盘。

### `nacremancer/session/continuity.py`

```python
SESSION_SCENE_TOPIC = "session_scene"
SESSION_SUMMARY_TOPIC = "session_summary"

@dataclass(frozen=True)
class PreviousSession:
    scene: str | None
    summary: str | None

def load(memory, *, with_whom: str) -> PreviousSession: ...
def save(memory, session: Session, *, with_whom: str) -> None: ...
```

`session.turns` 是只读 property（`scene().context["turns"]` 同源计数）。

## 不变量

线程归属、turn invariant、模型争用测量与 open seams 的单一来源是
`docs/architecture/companion-pipeline.md`；本文件不重复，改动前先读那边。

## 测试与已知边界

- 新增测试：`tests/nacremancer/session/test_continuity.py`、`tests/nacremancer/test_guard_sentence.py`、
  `tests/nacremancer/test_notice_worker.py`、`tests/nacremancer/voice/test_reply.py`、
  `tests/nacremancer/runtime/test_companion.py`（全部使用假 speaker/worker、`tmp_path` store，不碰 `data/`）。
- `session.turns` 沿用旧 `_turns()` 语义：第一条真实 user 消息会并入 seed，因此单次往返后
  `turns == 0`，`continuity.save` 在该会话只有一回合时会跳过。这是既有行为，未在本次重构中修改。
