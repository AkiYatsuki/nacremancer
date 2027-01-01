# Nacremancer

[English](README.en.md) | 中文

一个可插拔人格（persona）的伴侣运行时骨架：对话、长期记忆、关系模型、会话续接与梦循环，全部围绕同一个可替换的人格档案工作。

## 快速开始

环境：Python 3.14，依赖用 `uv` 管理（也可以自建 venv）。

```sh
uv sync
source .venv/bin/activate   # 让 Nacremancer 命令进入 PATH

# 运行指定人格（默认读取 personas/ani/；不存在时回退到 personas/example/）
Nacremancer run --persona ani

# 临时会话：照常读取记忆/关系上下文，但不写任何长期状态
Nacremancer run --persona ani --ephemeral

# 不激活 venv 也可以
uv run Nacremancer run --persona ani
```

`chat.py` 保留为底层调试入口，日常使用统一走 `Nacremancer run`。

模型和 provider 在 `nacremancer/config.py` 里配置；密钥等放在 `.env`（已被 gitignore）。

## 提供你自己的 persona

人格档案与引擎分离。用户只需要提供一个角色档案，其余通用对话/做梦契约由引擎提供。

### 快速创建（Setup Wizard）

运行交互式向导，按提示填写角色名、简介、喜好等字段：

```sh
uv run python scripts/setup/setup_wizard.py
```

向导会在 `personas/<name>/` 下生成完整人格目录：`persona.toml`、`core.md`、`prompts/`（可改的 chat/dream 契约）与 `memory/`（该人格独立的记忆库），并打印下一步启动命令。
也支持非交互模式：

```sh
uv run python scripts/setup/setup_wizard.py --non-interactive \
  --name Mira --path personas/mira --identity "24, curious and calm."
```

### 多个 persona

每个 persona 都是 `personas/` 下的一个平级目录（均被 `.gitignore` 忽略），各自维护人格文件、prompts 与记忆，例如 `personas/ani/`、`personas/mira/`。用 `--persona`（支持目录路径或直接写名字）或 `NACRE_PERSONA` 选择：

```sh
Nacremancer run --persona ani
Nacremancer run --persona mira
```

不同 persona 的 memory / relationship 数据库各自存放在 `<persona>/memory/` 下，互不共享：

- `<persona>/memory/memory.sqlite3`
- `<persona>/memory/relationship.sqlite3`

### 解析顺序

1. 命令行 `--persona PATH`（或显式调用 `persona.load_persona(path)`；裸名字 `ani` 会解析到 `personas/ani`）
2. 环境变量 `NACRE_PERSONA=/path/to/persona`
3. 仓库内的 `personas/ani/`（本地私有角色，已加入 `.gitignore`）
4. `personas/local/`（旧默认槽位，仅向后兼容）
5. `personas/example/`（仓库自带最小骨架）

### 目录格式（推荐）

把 `personas/example/` 复制一份即可（或用上面的 wizard）：

```sh
cp -r personas/example personas/ani
```

```
personas/ani/
  persona.toml          # 可选：name / scene
  core.md               # 必需：角色身份与性格档案（也接受 persona.md）
  prompts/
    chat-mode.md        # 可选：该 persona 专属的对话输出契约
    dream-mode.md       # 可选：该 persona 专属的做梦认知契约
  memory/
    memory.sqlite3      # 该 persona 的记忆库（运行时自动创建/读取）
    relationship.sqlite3# 该 persona 的关系库（运行时自动创建/读取）
```

旧的扁平写法（`chat-mode.md` / `dream-mode.md` 直接放在 persona 根目录）仍然兼容，但优先读取 `prompts/`。

`persona.toml` 示例：

```toml
name = "Nova"
scene = "You are Nova, talking with the user"
```

- `name` 会被注入所有引擎 prompt（终端说话人前缀、summary、notice、relationship render、relationship extractor、dream mode 等）。
- `scene` 省略时默认为 `You are {name}, talking with the user`。
- `prompts/chat-mode.md` / `prompts/dream-mode.md` 省略时使用仓库根 `prompts/` 下的通用默认契约；角色特有的说话方式放在自己的 `prompts/` 里。
- 任何 persona 文件或契约里的 `{name}` 占位符都会替换为 persona 的 `name`。
- 关系数据的 owner subject id 由角色名派生（例如 `Nova` → `subj_nova`），不同 persona 的关系记录互不混淆。

### 单文件格式（最简）

也可以直接给一个 Markdown 文件：

```sh
uv run python chat.py --persona ./my-character.md
```

```md
---
name: Nova
scene: You are Nova, talking with the user
---

# Nova Character Profile

- You are Nova, 24, warm and curious.
- ...
```

没有 frontmatter 时，文件名（去掉 `.md`）作为 `name`；chat/dream 契约使用默认版本。
运行时会话对 `messages[0]` 的拼接是 `core.md` + `chat-mode.md`；做梦使用 `core.md` + `dream-mode.md`。

## 环境变量

| 变量 | 作用 |
| --- | --- |
| `NACRE_PERSONA` | persona 目录或单文件路径 |
| `NACRE_MEMORY_WRITE` | `0/false/no/off` → 临时会话：只读，不写 memory/relationship/续接记录 |
| `NACRE_DEBUG` / `NACRE_DEBUG_STDERR` / `NACRE_DEBUG_PATH` / `NACRE_DEBUG_DIR` | 运行日志追踪 |
| `NACRE_TIMING` | 延迟计时输出 |
| `NACRE_RELATIONSHIP_LOG` | 关系抽取/校验调试输出 |

## 目录概览

| 路径 | 内容 |
| --- | --- |
| `nacremancer/` | 全部运行时代码（唯一 import root）：`runtime/`、`session/`、`memory/`、`system_one/`、`language/`、`relationship/`、`voice/`、`person_profile.py`、`config.py`、`persona.py`、`cli.py`、`chat.py` |
| `cli.py` / `chat.py` | 根目录薄入口（实现分别在 `nacremancer/cli.py`、`nacremancer/chat.py`） |
| `prompts/` | 通用 chat/dream 默认契约 + 抽取规则 |
| `personas/example/` | 最小示例 persona（公开骨架） |
| `personas/ani/` | 本地私有 persona：人格文件 + `prompts/` + `memory/`（gitignored） |
| `scripts/` | 评测/迁移/可视化/初始化脚本（`scripts/check` = import 检查 + 文档链接检查 + 全量 pytest） |

## 测试

```sh
scripts/check
```

测试只使用临时目录与示例 persona，不读写任何真实 persona 的 `memory/` 目录，也不依赖私有的 `personas/ani/` 目录。
