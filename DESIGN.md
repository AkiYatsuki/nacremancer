---
name: Ani Memory Atlas
description: A self-contained dark atlas for exploring Ani's two-layer memory graph.
colors:
  canvas: "#1f232b"
  stage: "#15181e"
  panel: "#2b303a"
  text: "#eceff4"
  text-muted: "#b8c2d4"
  text-faint: "#7b88a1"
  line: "rgba(216, 222, 233, 0.12)"
  line-strong: "rgba(216, 222, 233, 0.32)"
  fact: "#9aa3b2"
  association: "#ebcb8b"
  imagination: "#b48ead"
  supports: "#a3be8c"
  qualifies: "#ebcb8b"
  contradicts: "#bf616a"
  selected: "#eceff4"
typography:
  display:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"SF Pro Text\", \"Segoe UI\", Roboto, \"PingFang SC\", \"Noto Sans SC\", sans-serif"
    fontSize: "13px"
    fontWeight: 600
    lineHeight: 1.5
    letterSpacing: "-0.01em"
  body:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"SF Pro Text\", \"Segoe UI\", Roboto, \"PingFang SC\", \"Noto Sans SC\", sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.5
  label:
    fontFamily: "-apple-system, BlinkMacSystemFont, \"SF Pro Text\", \"Segoe UI\", Roboto, \"PingFang SC\", \"Noto Sans SC\", sans-serif"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.5
  mono:
    fontFamily: "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.5
rounded:
  xs: "4px"
  sm: "5px"
  md: "6px"
  none: "0"
spacing:
  xs: "4px"
  sm: "6px"
  md: "8px"
  lg: "12px"
  xl: "16px"
components:
  control:
    backgroundColor: "transparent"
    textColor: "{colors.text-muted}"
    typography: "{typography.label}"
    rounded: "{rounded.sm}"
    padding: "0 9px"
    height: "28px"
  control-active:
    backgroundColor: "rgba(236, 239, 244, 0.08)"
    textColor: "{colors.text}"
  search:
    backgroundColor: "rgba(236, 239, 244, 0.03)"
    textColor: "{colors.text}"
    typography: "{typography.label}"
    rounded: "{rounded.sm}"
    padding: "0 8px"
    height: "28px"
  panel:
    backgroundColor: "{colors.panel}"
    textColor: "{colors.text}"
    rounded: "{rounded.none}"
    padding: "14px 16px 18px"
    width: "340px"
  hover-card:
    backgroundColor: "{colors.panel}"
    textColor: "{colors.text}"
    rounded: "{rounded.md}"
    padding: "10px 12px"
    width: "260px"
  badge:
    backgroundColor: "transparent"
    textColor: "{colors.text-muted}"
    typography: "{typography.label}"
    rounded: "{rounded.xs}"
    padding: "1px 6px"
  edge-row:
    backgroundColor: "transparent"
    textColor: "{colors.text}"
    typography: "{typography.body}"
    rounded: "{rounded.none}"
    padding: "7px 4px"
---

# Design System: Ani Memory Atlas

## Overview

**Creative North Star: "静默观测台 (The Quiet Observatory)"**

Memory Atlas 是一张本地打开的数据地图：观众不是来读一篇报道，而是来观察一个持续生长的记忆网络。界面把所有的光都留给图本身——暖灰的事实点、琥珀色的联想、紫色的想象——外围的应用栏与检查器只提供克制的导航与读数。安静是它存在的意义。

视觉世界是一个桌面工具应用壳，而不是网页卡片：单行应用栏、全幅图谱画布、可停靠的右侧检查器。所有控件统一为无边框的 28px 高扁平按钮（`.ctl`），靠背景色阶表达 hover / active / pressed；不再出现胶囊 chip、描边按钮、浮动圆角卡片与重阴影。中文界面里保留 schema 字段（`supports` / `qualifies` / `contradicts`）与时间戳，其余文案一律用产品自己的语言。

明确拒绝：装饰性径向光晕、零偏移 drop-shadow 发光、渐变文字、卡片套卡片、胶囊筛选器、浮动面板阴影、emoji 充当界面图标、双语重复标签、标题上方 kicker。节点内部的主题 emoji 来自数据本身，属于例外。

**Key Characteristics:**
- 单行应用栏 + 全幅画布 + 停靠检查器；靠 1px 分隔线而不是浮动卡片划分区域。
- 深色单主题，颜色只承担数据编码与选中态职责。
- 所有按钮共享同一套 `.ctl` 规范（28px 高、5px 圆角、无边框、背景色阶反馈）。
- 圆角克制：控件 5px、hover 卡片 6px、标签 4px，面板与舞台为直角。
- 动效只服务于状态变化与时间线播放，且尊重 `prefers-reduced-motion`。

## Colors

Nord 系深色调色板，语义色用于记忆类型与关系类型，中性色用于界面骨架。

### Primary

- **Association Amber** (#ebcb8b)：第二层记忆（联想）节点、选中焦点环、播放状态强调色。
- **Imagination Mauve** (#b48ead)：想象节点。

### Secondary

- **Fact Slate** (#9aa3b2)：第一层事实节点，半径与透明度随度数增长。
- **Supports Moss** (#a3be8c) / **Qualifies Amber** (#ebcb8b) / **Contradicts Red** (#bf616a)：仅在该边被 hover 或选中激活时着色；未激活的边一律使用中性线色 `rgba(216,222,233,.13)`。

### Neutral

- **Canvas Ink** (#1f232b)：应用栏与页面底色。
- **Stage Ink** (#15181e)：图谱舞台底色，比画布再深一阶以突出节点。
- **Panel Slate** (#2b303a)：停靠检查器与 hover 卡片。
- **Text Frost** (#eceff4) / **Muted Slate** (#b8c2d4) / **Faint Slate** (#7b88a1)：正文、次级信息、辅助标签三级文字。

### Named Rules

**The Chrome Recedes Rule.** 画布、应用栏与检查器不得与图谱争夺注意力：默认状态只用中性灰线与低透明度表面，颜色只出现在数据编码与焦点态上。

## Typography

**Display / Body Fonts:** 系统无衬线栈（`-apple-system, "SF Pro Text", "PingFang SC", "Noto Sans SC"`），西文与中文共用同一字重节奏。**Mono Font:** 系统等宽栈，只用于时间戳、节点 ID 与 schema 字段。

### Hierarchy

- **Display** (600, 13px, `-0.01em`)：应用栏标题 `Memory Atlas`，副标题 12px 400 弱化。
- **Title** (600, 15px)：检查器节点标题；hover 卡片标题为 13px 600。
- **Body** (400, 14px/1.5，检查器正文 1.58)：记忆正文与边行；控件与搜索为 12px。
- **Label** (400, 12px)：控件、元数据、边邻居；区块小标题 11px 600。
- **Micro** (400, 10px)：节点标签（带 3px 舞台底色描边）、播放读数与类型 badge。

**The Two-Line Label Rule.** 节点标签最多 26 个字符并截断为 `…`；超过一行的内容交给 hover 卡片（4 行 clamp）与检查器，不在画布上堆叠。

## Layout

单屏桌面工具壳：`.appbar`（品牌、搜索、类型筛选、播放组、视图组）→ `main`（`.stage` 画布 + `#panel` 停靠检查器）。

- 应用栏固定 28px 高控件、上下 8px 内边距、底部 1px 分隔线；逻辑从左到右：**定位（品牌/搜索/筛选）→ 时间（播放）→ 视图（适应/标签）**，组间用 1px 竖线分隔，播放组 `margin-left:auto` 靠右。
- 舞台全幅铺满剩余空间，无外边距、无圆角、无边框；检查器作为 flex 子项停靠右侧，关闭时宽度 0，打开时宽 340px（`border-left` 1px），内容固定在 `.panel-body` 内滚动，窗口或检查器尺寸变化通过 `ResizeObserver` 触发画布重新适配。
- `max-width:920px` 时 `main` 改为纵向：检查器变为底部抽屉（高度 0 → 55vh，`border-top` 1px），分隔线隐藏。
- 间距节奏：2 / 4 / 6 / 8 / 12 / 16px。

## Elevation & Depth

平面分层：应用栏、舞台与检查器共用同一平面，仅靠 1px 分隔线与底色色阶（#1f232b → #15181e → #2b303a）区分，不添加阴影或光晕。

**Shadow Vocabulary**
- `0 8px 24px rgba(0,0,0,.35)`：仅 hover 卡片使用，用于从画布中浮起。

**The No Halo Rule.** 节点、边与面板不使用任何彩色 glow / drop-shadow；层级由描边、透明度、缩放与底色色阶表达。

## Shapes

- **rounded.xs 4px**：类型 badge、关键词标签。
- **rounded.sm 5px**：所有控件（`.ctl`、搜索框、速度选择）。
- **rounded.md 6px**：hover 卡片。
- **rounded.none 0**：舞台、停靠检查器、边行列表（仅用 1px 底边分隔）。
- 节点形状：事实为圆点（半径 4.5–9px，随度数增大）；联想/想象为主题 emoji 图标（22px），无描边容器。

## Components

**Control (`.ctl`)** — 全界面唯一的按钮规范：无边框、`height:28px`、`padding:0 9px`、`border-radius:5px`、12px 文字、透明背景。hover 使用 `surface-2` 背景与 `--text`；`aria-pressed="true"` / `.active` 使用 `surface-3` 背景；`aria-pressed="false"` 文字降到 `--faint`；禁用态 0.4 透明度。播放、跳过、适应视图、标签、类型筛选、清除选择、面板关闭全部复用此规范。

**Search Field** — 与 `.ctl` 同高的搜索槽（28px、圆角 5px、`surface-1` 背景、透明边框），左侧 13px 描边放大镜 SVG，聚焦时显示 `line-strong` 边框与 `surface-2` 背景，右侧显示等宽数字的匹配计数。

**Type Filter** — `.ctl` 实例，内含 6px 类型色点、中文类型名与计数；pressed 状态高亮，未选中时色点透明度 0.45。

**Playback Group** — 纯文字 `.ctl`（播放/暂停/继续、跳过）+ 原生 `select.ctl` 速度（1×/2×/4×/8×）+ 等宽数字状态读数（`日期 · 游标 / 总数`）。

**Hover Card** — 600ms 延迟出现的 260px 浮层：标题 + 类型 badge + 4 行正文摘要；6px 圆角、1px `line` 边框、单一低阴影，靠近视口边缘时自动翻转到节点下方。

**Detail Panel** — 右侧 340px 停靠检查器：内部滚动、无阴影、直角、左侧 1px 分隔线。内容依次为 sticky 关闭按钮（12px 描边 SVG）、节点标题、类型 badge、正文、元数据网格（关键词 / 置信度 / 发生 / 记录 / ID）、关系列表（等宽 kind + 方向 + 短 ID + 对方标题）、清除选择 `.ctl`。

**Graph Stage** — SVG 物理图：事实节点带半径/透明度编码，边默认中性灰，激活时按 kind 着色（supports 实线、qualifies 虚线、contradicts 点线），节点选中时放大并提亮标签。

## Do's and Don'ts

### Do:

- Do 所有按钮使用同一套 `.ctl` 规范，不按位置或功能另造样式。
- Do 用 1px 分隔线与底色色阶区分应用栏、舞台、检查器。
- Do 用语义色区分记忆类型（事实 `#9aa3b2`、联想 `#ebcb8b`、想象 `#b48ead`）与边关系（supports `#a3be8c`、qualifies `#ebcb8b`、contradicts `#bf616a`）。
- Do 用自绘内联 SVG（1.5 描边）绘制界面图标，保持单一描边风格。
- Do 在 `prefers-reduced-motion: reduce` 下把动画与过渡压到 0.001ms。
- Do 保持中文界面文案，仅对 schema 字段（边 kind、ID）使用英文。

### Don't:

- Don't 添加彩色光晕、径向渐变背景或零偏移 drop-shadow。
- Don't 使用胶囊形（999px）筛选器、描边按钮或浮动圆角面板。
- Don't 在标题上方添加 kicker / eyebrow 文案。
- Don't 用 emoji 或 Unicode 符号（`▶` `⌕` `×`）充当界面图标。
- Don't 重复展示同一信息（如工具栏已有类型筛选时不再放同色图例）。
- Don't 在舞台角落堆放诊断信息（生成时间、数据库路径等）。
- Don't 使用 `body.light` 之类的未接线主题死代码；如需浅色主题须带完整切换入口。
