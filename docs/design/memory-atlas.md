---
name: Nacremancer Memory Atlas
description: A self-contained dark atlas for exploring the two-layer memory graph.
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

---

# Living Prototype (v3)

独立视觉原型：`scripts/visualize/visualize_memory_living.py` + `scripts/visualize/memory_atlas_living.html`，只读真实 DB，不替代原 Atlas（`scripts/visualize/visualize_memory.py`）。以下记录已与用户确认的方向与实现规格，供后续迭代参考。

## 方向决策（本轮确认）

- **背景流场 ≠ 边**：背景是连续速度场的积分曲线；图边另行处理，不要把两者混为一谈。
- **流动可读性**：不用虚线；在线宽、透明度、亮度上做**单向渐变**（上游暗细 → 下游亮粗）表现方向。
- **色彩**：灰度主体（背景、流线、节点、文字）+ 仅 association 膜局部薄膜干涉色散；不整屏反色。
- **改动范围**：在现有 `memory_atlas_living.html` 上重写渲染管线，数据层与图模型接口保留。
- **面板形状**：彻底无框纯文字。搜索框、结果列表、hover 卡、右侧详情、关闭按钮全部去掉边框/背景/反色块，只保留文字、细分隔线与文字阴影。
- **边（图语义关系）**：采用**等高线带**（contour band）：核心线 + 平行细线（多级偏移），亮度沿边单向渐变；不再使用虚线、流动 dash 或 qualifies 刻度。
- **focus 相机**：选中节点 + **全部 1-hop 邻居**视为局域系统，取包围盒适配画面（左侧避让详情栏），缩放限制 `0.40–2.2`。
- **导航**：取消拖拽背景与滚轮缩放；只能点节点 focus、点空白 / Esc / Reset 回全图。
- **replay**：节点按 `created_at` 顺序入场，沿背景流上游滑入（fast-in ease-out，`1-(1-x)^4`，0.85s），边随之部分生长（0.8s）；association 膜从 0.30 倍向外扩展。
- **膜材质**：去掉 `difference` 反色合成；半透明径向渐变灰体 + 边缘油墨扩散晕（`shadowBlur`）+ 内部 4 级等高线环；边缘叠薄膜干涉色散（紫/青/橙/品红极低饱和渐变）。油墨扩散入场时更强，常态也保留。
- **节点**：facts 不再使用 `difference`，source-over 绘制。

## 渲染实现对应（第三轮已落地）

- 背景流场：见下节。
- 边：`drawEdges()` + `strokeQuadPartial(c, frac, ox, oy)` + `curveNormalScreen()`；qualifies 使用更密的 5 层轮廓线（`[0, ±0.85, ±1.8]`），其余 5 层（`[0, ±1.1, ±2.4]`）。
- 膜：`drawAssociation()`（径向半透明填充、软晕、4 级等高线、边缘色散）；`associationPath()` 可传入含入场缩放的 `k`。
- 相机：`focusCameraOn()` 取 1-hop 包围盒适配；`wheel` 监听与拖拽平移逻路已删除。
- 回放：`nodeVisibility()` / `edgeVisibility()` 改为 fast-in ease-out；`drawFact()` / `drawAssociation()` 按 `vis` 沿流场反向偏移入场。

## 背景速度场规格

### 场函数（无散流函数形式）

```
dx/dt = v(x, t),   v = (∂ψ/∂y, -∂ψ/∂x)
ψ(x, y, t) = base·y + amp·fbm(x·s + t·advX, y·s + t·advY)
```

- `fbm` 为值噪声叠加（`smoothstep` 插值，2 octaves），实现 `fbmD()` 同时返回值与解析偏导（单次遍历，`C1` 连续）。
- 参数（`FIELD`）：`s=0.0011`、`advX=0.012`、`advY=-0.008`、`amp=24000`、`base=9`。
- 典型速度量级约 30–60 world units/s，噪声相关长度约 `1/s ≈ 900` world units。
- `flowDir()` 返回该场的单位方向（供节点物理、膜 warp、replay 入场使用），并附带 `speed`。
- 背景流线由 `flowVec()` 驱动，与节点运动共享同一个场。

### 数值积分

- **RK4** 固定步长 `h = 0.24s`，每条流线 56 步；步长相对噪声特征尺度极小（一步约 7–15 world units），稳定且无方向跳变。
- 流线种子固定（确定性网格 12×7，带种子抖动），每帧从同一种子按当前时刻的场重新积分：场平滑变化 → 曲线连续变形，不会出现重新播种的跳变。
- 速度接近 0 时（`speed ≤ 1.5`）停止绘制，避免滞点附近抖动。

### 时间演化

- 仅通过噪声域随时间的**匀速平移**（`t·advX, t·advY`，约 8–11 world units/s）与恒定基流体现含时性；场在时间上 `C1` 连续。
- **禁止**逐帧随机扰动或每条流线独立的随机相位跳跃（相位只用于沿线的亮度波，随场连续推进）。

### 连续性与不交叉保证

1. `ψ` 为有限 octave 的 `smoothstep` 值噪声 + 线性项 → `C1`，故 `v = (ψ_y, -ψ_x)` 至少 `C1`。
2. 构造上 `∇·v = ∂²ψ/∂x∂y - ∂²ψ/∂y∂x = 0`（无散/不可压），流线即 `ψ` 的等值线；不同等值线不相交，仅在 `v=0` 的孤立滞点处退化。
3. 固定步长 RK4 为四阶精度；同一时刻瞬时场的积分曲线不会穿越（解的唯一性）。
4. 无散性使“均匀空间密度播种 → 流线间距 ∝ 1/速度”：慢速区自然密集、快速区自然稀疏，密度与速度变化是物理结果而非随机叠层。

### 渲染编码（不用虚线）

- 每条流线每帧积分后在屏幕空间按段量化到 6 个强度桶（`Path2D`），逐桶一次 `stroke`。
- 沿线强度 = 非对称行波包络 `surge(u)`（上游缓升、下游陡降，`u ∈ [0,1)`，随 `t·flowRate` 推进）× 局域速度归一化（`clamp(speed/44, 0.5, 1.85)`）。
- 桶级别 `lv ∈ [0,1]` 映射：`alpha = (0.045 + 0.30·lv) · dim`，`lineWidth = 0.55 + 1.15·lv`。
- 焦点态整体 `dim = 1 - 0.55·(1 - focusEmph)` 压暗，不改变场。
- 不出现 `setLineDash` / `lineDashOffset`。

### 性能约定

- 每帧场求值次数 ≈ 种子数 × 步数 × 4（RK4）；当前 84 × 56 × 4 ≈ 1.9 万次 `fbmD`（每次 2 octave、8 次 hash）。
- 屏幕外线段跳过（`margin=140px`），背景不分配每帧大对象（Path2D 桶复用创建）。

---

# Living Prototype V04 — Remove Fake Physics

> V03 的薄膜干涉/彩色/径向渐变膜/同心纹/光晕/正弦摆动/边平行线已全部删除，不再作为方向。以下是当前有效规格。

## 保留

- UI 结构、搜索、hover、详情浮层（详情仅保留标题/主题/正文/关联列表，去掉 kicker 与 metadata）。
- Focus 相机：选中节点 + 全部 1-hop 邻居适配画面，避开右侧详情栏。
- 深色背景、grayscale、数据模型与语义边。
- 详情浮层用定向透明渐变（向画布方向淡出），无玻璃拟态。

## 删除

- `thinFilmRGBA` / `wavelengthRGB` 及相关薄腔干涉色散；所有 hsla/彩色输出。
- `createRadialGradient` 膜盘；`shadowBlur`/光晕/光圈；同心装饰环；正弦摆动膜；边两侧平行装饰线。

## 背景流场（V04）

- 场：`ψ(x,y,t) = base·y + amp·fbm(x·s + t·advX, y·s + t·advY)`，`v = (ψ_y, -ψ_x)`（运动学无散模型，不宣称物理流体）。
- **Tracer 系统**：持久粒子（`tracers[]`，17×11 抖动网格确定性播种，池随机序重播）。每帧在固定 1/60s 步长中用时间相关 RK4（`t, t+h/2, t+h`）推进；每 `0.10s` 向 trail 追加采样点，保留最多 30 个点（约 3s 轨迹）；越界（±1500×±980）或寿命 >32s 从确定性种子池重生，控制密度不发散。
- 绘制：trail 按“年龄（旧→新，幂 1.6）× 局域速度”分为 6 档，越新越亮越粗；不画虚线。
- 视觉层次：背景低对比（alpha 0.018–0.163，宽 0.30–0.92px）；语义边单线无装饰（assoc–assoc 1.25px/0.46，fact–assoc 0.95px/0.38，乘 emphasis）。

## Association 边界（由真实成员节点生成）

- 对每个 association，取其真实 fact 邻居为一组（`memberFacts`）+ 自身弱权重，构造标量密度场：
  `F(p) = 0.42·exp(-|p-n|²/(2·36²)) + Σ_m vis_m · exp(-|p-m|²/(2·36²))`。
- 阈值 `0.34`，从外向内射线步进 + 8 次二分提取最外交点，得到 72 个均匀角度样本；每帧状态点 `boundary[i]` 先按共享流场 `v(p,t)` 微幅平流（系数 0.55），再以 `1-exp(-3·dt)` 向当前等值面回拉，保持锚定到真实成员分布。
- 曲率平滑（0.72 自 / 0.14 邻）+ 切向等距修正（0.10）保持近似均匀采样与克制曲线。
- 绘制：单色描边（alpha 0.10–0.36）+ 极克制平涂半透明填充（0.020–0.070）；无其他内部纹理。
- Replay 时密度场中成员权重乘以 `nodeVisibility`，因此边界随真实成员到达逐步长出来。

## 节点动力学（V04）

- 去掉每节点独立正弦/轨道振荡。
- 每帧固定步长：
  - 确定性布局锚点弹簧：`F_anchor = spring · (anchor − x)`（assoc 0.0022，fact 0.0034），锚点来自 `layoutGraph()` 的确定性布局。
  - 共享场弱推力：`F_flow = 0.006 / 0.008 · flowDir(x,t)`，仅作弱漂移。
  - 阻尼：assoc 0.86 / fact 0.88，限速 0.28。
  - 短程排斥：fact–fact / fact–assoc / assoc–assoc，防止重叠。
- 实时运动来自共享场 + 弱局部形变；结构变化仅来自真实数据与 replay；强调变化来自 hover/selection 显式交互。

## Replay：Chronological Emergence

- 启动时为每个节点沿含时速度场从锚点**反向 RK4 积分** 42 步（h=-0.032）生成入场轨迹 `entryPath`（上游→锚点）。
- 节点按 `created_at` 顺序（边按 `created_at` 且晚于两端点）开始；`nodeVisibility` 为 `1-(1-x)^3`，节点沿 `entryPath` 走真实场线路径到达锚点并带短拖尾（`drawEntryTrail`）。
- 边随端点出现后按二次曲线部分生长；association 边界因成员权重逐步激活而自然长出。
- 全局背景场与 tracer 全程保持运动。命名：chronological emergence，不宣称历史布局重建。

## 验证交付物（`tmp/atlas_shots/`）

1. `v04_static.png` — 静态灰度构图（`#still`）。
2. `v04_tracers.png` — 背景流场与移动 tracer 轨迹。
3. `v04_boundaries.png` — 由真实成员节点密度场提取的 association 边界。
4. `v04_focus.png` — 局域系统 focus 状态（`#select=<id>&still`）。
5. `v04_replay_mid.png` / `v04_replay_end.png` — replay 中段与完成（`#replay`）。
