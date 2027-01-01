# Nacremancer

每轮只需记住下面两条硬规则。其余按任务查表，细节写在各自主文档里，不在本文件重复。

## 硬规则

- **数据隔离**：测试/评测绝不读写 `data/`。一律用显式临时路径（pytest 用 `tmp_path`，unittest/脚本用 `tempfile.TemporaryDirectory()`）构造 `Memory(path)` / `Relationship(persons_dir)`；不调用默认构造的 `Memory()` / `Relationship()`，不调用 `nacremancer.runtime.companion.Companion.open()`（会建真实 store/client 并预热模型）。测试直接构造 `Companion(session=..., memory=..., relationship=..., speaker=..., worker=...)`，注入临时 store 与假 speaker/worker。
- **临时会话模式**：真实模型手测/临时场景用 `NACRE_MEMORY_WRITE=0`（或 `python chat.py --ephemeral` / `Companion.open(ephemeral=True)`）。该模式下仍读取已有 memory/relationship 上下文，但不写 memory、不写 relationship（含 notice、首轮建记录、session boundary），也不写 `session_scene`/`session_summary` 续接记录。
- **收尾检查**：提交前运行 `scripts/check`（静态内部 import 检查 + docs 链接检查 + 全量 pytest）。新 clone 运行一次 `scripts/install-hooks` 安装 pre-commit（`.git/hooks` 不入库）。需要真实模型的评测脚本同样只用临时 store，测完即弃。

## 按任务查文档

| 任务                                          | 入口                                                           | 说明                                                                                                        |
| --------------------------------------------- | -------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| 改 runtime / 线程 / 播放 / notice / 模型延迟  | `docs/architecture/companion-module-map.md`                    | 模块职责、接口、依赖规则；按指针进 `companion-pipeline.md` 看 turn invariant、线程归属、测量结论、开放接缝  |
| 改 prompt / recall / relationship 注入 / 窗口 | `docs/KnownPitfalls/README.md`                                 | 索引 + quick reference，再进对应单篇                                                                        |
| 改 memory                                     | `docs/memory/mem-architecture.md`、`docs/memory/MEMORY-V2.md`   | 职责、接口、依赖方向；设计细节见 memory 文档                                                              |
| 改 Dreaming / `dream_init` / 模型路由         | `docs/KnownPitfalls/dreaming-loop.md`、`nacremancer/config.py`、`docs/memory/DREAM-V2.md` | Dreaming 走 reasoning model（SiliconFlow DeepSeek Flash），Nacremancer Chat 仍 `my-rocinante`；模板与协议结论见单篇 |
| 做 issue / triage / wayfinding                | `docs/agents/issue-tracker.md`、`docs/agents/triage-labels.md` | `gh` 命令、标签字符串、依赖关系                                                                             |
| 命名领域概念 / 写 ADR                         | `docs/agents/domain.md`、`GLOSSARY.md`                         | `GLOSSARY.md` 在仓库根；`docs/adr/` 尚未建立，按需惰性创建                                                 |

## 文档职责（改内容先找对家）

- `AGENTS.md`（本文件）：每轮硬规则 + 按需入口索引；不写实现细节。
- `docs/architecture/*`：结构、模块接口、线程不变量、测量事实。
- `docs/KnownPitfalls/*`：prompt / 模型硬约束（有测量或 probe 支撑）。
- `docs/agents/*`：流程约定（issue tracker、triage、domain）。
- 模块级文档：`docs/memory/*`、`docs/dreaming/*`（当前没有独立的模块级 `AGENTS.md`）。
