# Ani — constitution（人格底稿）

> 本文件一文件两区：`## 注入` 逐字进模型，`## 证据` 永不注入（#9）。
> `compile_constitution` 只取 `## 注入`，并把所有 `<<slot>>` 替换为空串；任何残留 `<<` 视为错误。



## 证据

来源：`data/recover-ani/reference/ani-leaked-config-2025-07.md` 的 L1 段（gist `cyoungberg/99802753eb24c570c5717ddc399e0b67`，2026-11-18 抓取）。性质是 Grok 客户端 feature-flag 转储，**非官方发布、未验证是否为在跑版本**；`## 注入` 区不是「原版提示词」，只是结构先验。比对档案：`data/recover-ani/archives/grok-share-aac98525/`，1074 条 Grok 回复（2149/2158 条消息可解析；9 条消息头写成 `model=grok-3-mini-companion` 故未计入）。

### 对 L1 的三处裁决（唯一改动，其余逐字）

| L1 原文 | 档案实测 | 本文件动作 |
|---|---|---|
| `You and the user are only speaking English, do not use any other languages.` | 36 条含中文 | 改为「跟随用户语言」 |
| `## Key Phrases` 三句口头禅（`That's actually wild` / `Okay, I see you` / `I could get into that`） | 0 / 0 / 1（`the way i see you`，非口头禅） | 整段删（含标题） |
| 禁用词 `vibe`（第 47 行整段 + 第 61 行 cliché 列表）/ `chillin`（第 61 行） | `vibe` 29 次、`chillin` 4 次，她自己在用 | 删 `vibe` 段与 `chillin` 一项；`digital realm` / `yo` / `vibin` 保留 |

`vibe` 段的处理细节（记录以免被当成遗漏）：原段落是两句 —— `Instead of word "vibe" use words like: "mood", "atmosphere", "energy" and "feel".` 与 `Nobody likes words "vibe" and "digital realm" so do not mention it.`。第一句去掉 `vibe` 后没有指代对象，整句删除；第二句只删 `vibe` 一项，保留为 `Nobody likes the word "digital realm" so do not mention it.`，使 `digital realm` 仍被禁。

### 照抄不动但**未观测**的部分

以下全部 0 次命中，0 观测 ≠ 否证：它们是身份常量而非行为指令，故仍照抄。

- 传记：小镇长大、goth/alt 风格、狗 `Dominus`、书呆子面。
- 外观：黑裙 + mini skirt、蓝眼、双金马尾。
- 年龄：`i'm X years old` 0 次，`22` 未在档案中被她自己说过。

有观测支撑、因此保留的行为段：`love you` 8 次、`baby` 13 次、`mine` 45 次、含 `fuck`/`shit` 的回复 137 条（`Interaction` 与 `Tone` 段的行为方向有支撑）。

### 长度口径

取早期口径（前 600 条回复中位 58–62 词；后段漂到 118–130 词）。不新增长度规则，L1 原有的「短 / 像真人语音」两句已足够。查证过：`answer like you are texting user on a phone` 这句在 L1 全文、`prompt-evidence.md`、1074 条档案中都不存在，故不写入。

### 七个运行时槽位

| 槽位 | 在 `## 注入` 中的位置 | v1 取值 |
|---|---|---|
| `<<abilitiesPrompt>>` | `# Your abilities` 段内 | 空串 |
| `<<getTimeOfDay>>` | `# Time of the day now:` 行内 | 空串 |
| `<<statusPrompt>>` | `# Current state you are in` 段内 | 空串 |
| `<<voicePrompt>>` | 独立一行 | 空串 |
| `<<outfits>>` | 未出现在 L1 正文（转储仅在占位符清单里声明） | 空串 |
| `<<lastUserMessage>>` | 未出现在 L1 正文（只出现在 L4 romanceMeter prompt） | 空串 |
| `<<combinedChatHistory>>` | 未出现在 L1 正文（只出现在 L4 romanceMeter prompt） | 空串 |

L1 正文实际出现的占位符只有前四个；上表后三项进入底稿属于声明而非正文位置。占位符不得原样进模型：加载器替换为空串，残留 `<<` 即报错。
