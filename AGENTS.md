# Ani

## Agent skills

### Issue tracker

Issues and specs live as GitHub issues in `AkiYatsuki/ani-forge` (uses the `gh` CLI). See `docs/agents/issue-tracker.md`.

### Triage labels

Five canonical triage roles with default strings (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: root `GLOSSARY.md` + `docs/adr/`. See `docs/agents/domain.md`.

### Architecture

One turn's flow through reply, playback and notice — threads, ownership, measured model-contention facts, and the seams left for barge-in / notice tuning: `docs/architecture/companion-pipeline.md`.

### Guardrail

`scripts/check` runs a static internal-import check plus full pytest; install it as a pre-commit hook once per clone with `scripts/install-hooks` (`.git/hooks` is untracked). Tests may not import `chat.py` / `runtime.py`, so a broken entrypoint import would otherwise ship with green tests — see `scripts/check_imports.py`.

### Test isolation（强制）

测试与评测必须和 Ani 的真实数据彻底隔离，**绝不能读写 `data/`**（`data/memory/ani_memory.sqlite3`、`data/relationship/ani_relationship.sqlite3` 是用户真实状态）。

- 一律传入显式临时路径：pytest 用 `tmp_path`，unittest/脚本用 `tempfile.TemporaryDirectory()`，再构造 `Memory(path)` / `Relationship(path)`。
- **禁止在测试里直接调用 `Memory()` / `Relationship()`** 的默认构造：`DEFAULT_DB_PATH` 指向 `data/`，会污染真实存储。
- **禁止在测试里 import `chat.py` / `runtime.py`**：它们在 import 时就实例化 `Memory()`、`Relationship()` 等，副作用直接落到 `data/`。需要测逻辑就抽取纯函数/模块单独测。
- 需要真实模型调用的评测脚本（如 `scripts/eval_relationship_proposal.py`、`scripts/measure_relationship_prompt_eval.py`）同样只能用临时目录建 store，测完即弃。
- 测试/评测产物不得写回 `data/`；若发现污染，视为测试 bug，先修复隔离再继续。
