# Nacremancer

[English](README.en.md) | 中文

一个可插拔人格（persona）的伴侣运行时骨架：对话、长期记忆、关系模型、会话续接与梦循环，全部围绕同一个可替换的人格档案工作。

## 快速开始

环境：Python 3.14，依赖用 `uv` 管理（也可以自建 venv）。

```sh
uv sync

# 默认读取 personas/local/（本地私有角色）；不存在时回退到 personas/example/
uv run python chat.py

# 显式指定人格目录或单文件
uv run python chat.py --persona personas/example

# 临时会话：照常读取记忆/关系上下文，但不写任何长期状态
uv run python chat.py --ephemeral
```

模型和 provider 在 `config/models.py` 里配置；密钥等放在 `.env`（已被 gitignore）。

## 提供你自己的 persona

人格档案与引擎分离。用户只需要提供一个角色档案，其余通用对话/做梦契约由引擎提供。

### 快速创建（Setup Wizard）

运行交互式向导，按提示填写角色名、简介、喜好等字段：

```sh
uv run python scripts/setup_wizard.py
```

向导会在 `personas/local/`（默认槽位）或 `personas/<name>/` 下生成 `persona.toml` + `core.md`，并打印下一步启动命令。
也支持非交互模式：

```sh
uv run python scripts/setup_wizard.py --non-interactive \
  --name Mira --path personas/mira --identity "24, curious and calm."
```

### 多个 persona

`personas/local/` 只是默认私有槽位；你可以在 `personas/` 下放多个平级目录（均被 `.gitignore` 忽略），例如 `personas/local/`、`personas/mira/`、`personas/atlas/`，再用 `--persona` 或 `NACRE_PERSONA` 选择：

```sh
uv run python chat.py --persona personas/mira
```

### 解析顺序

1. 命令行 `--persona PATH`（或显式调用 `persona.load_persona(path)`）
2. 环境变量 `NACRE_PERSONA=/path/to/persona`
3. 仓库内的 `personas/local/`（本地私有角色，已加入 `.gitignore`）
4. `personas/example/`（仓库自带最小骨架）

### 目录格式（推荐）

把 `personas/example/` 复制一份即可：

```sh
cp -r personas/example personas/local
```

```
personas/local/
  persona.toml      # 可选：name / scene
  core.md           # 必需：角色身份与性格档案（也接受 persona.md）
  chat-mode.md      # 可选：覆盖 prompts/chat-mode.md（对话输出契约）
  dream-mode.md     # 可选：覆盖 prompts/dream-mode.md（做梦认知契约）
```

`persona.toml` 示例：

```toml
name = "Nova"
scene = "You are Nova, talking with the user"
```

- `name` 会被注入所有引擎 prompt（终端说话人前缀、summary、notice、relationship render、relationship extractor、dream mode 等）。
- `scene` 省略时默认为 `You are {name}, talking with the user`。
- `chat-mode.md` / `dream-mode.md` 省略时使用 `prompts/` 下的通用默认契约。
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
| `persona.py` / `prompts/` | persona 加载器与通用 chat/dream 契约 |
| `personas/example/` | 最小示例 persona（公开骨架） |
| `personas/local/` | 本地私有 persona（gitignored） |
| `runtime/`、`session/`、`brain/`、`relationship/`、`voice/` | 运行时、会话、记忆/做梦、关系模型、语音 |
| `scripts/` | 评测与检查脚本（`scripts/check` = import 检查 + 文档链接检查 + 全量 pytest） |

## 测试

```sh
scripts/check
```

测试只使用临时目录与示例 persona，不读写 `data/`，也不依赖私有的 `personas/local/` 目录。
