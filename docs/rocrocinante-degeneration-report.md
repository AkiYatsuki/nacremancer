# Rocinante Model Degeneration — Diagnosis Report

Model: `my-rocinante` → `TheDrummer_Rocinante-X-12B-v1-Q4_K_M.gguf` (Mistral-Nemo 12B architecture, Tekken tokenizer).
Runtime: Ollama 0.40.21 (llama.cpp runner). Investigation date: 2026-12-06.
No production code or model files were modified; no model was rebuilt.

## TL;DR

1. **Confirmed root cause — sampling penalty stack.** The effective runtime config is
   `repeat_penalty=1.2` applied over the **entire context** (`repeat_last_n=-1` → 4096),
   plus `presence_penalty=0.6` and `frequency_penalty=0.3`. This off-distribution penalty
   stack is what produces Unicode/symbol spam and synonym-list runaway. Removing *either*
   the full-context window or the repeat penalty makes the model clean (0/8 vs 3/8 problem runs).
2. **Confirmed config bug — DRY is not active.** Ollama 0.40.21 rejects `dry_multiplier`,
   `dry_base`, and `dry_allowed_length` as `"invalid option provided"`. The sampler runs with
   `dry_multiplier=0.000` every time. `dry_allowed_length=1` is inert.
3. **Ruled out — tokenizer/chat-template mismatch.** GGUF metadata is internally consistent;
   runtime template is the embedded Tekken `[INST]` template; BOS/EOS correct; generation
   stops on EOS normally.
4. **Not context overflow.** Prompt = 1517 tokens vs `num_ctx=4096`. `done_reason=length`
   is the `num_predict` cap, not truncation.
5. **Quantization / fine-tune are secondary or unproven.** Only one GGUF exists (Q4_K_M) and
   no base model is available. With identical weights, `DEFAULT` sampling was 0/8 degenerate,
   so weights are not the dominant cause.

## A. Model integrity & compatibility

| Property | Value | Assessment |
|---|---|---|
| `general.name` | `Rocinante X 12B v1` | TheDrummer fine-tune |
| architecture | `llama`, 40 layers, 5120 hidden, 131072 ctx | Mistral-Nemo 12B family |
| tokenizer | `gpt2` model, `pre=tekken`, vocab 131072 | correct for Nemo |
| BOS / EOS / UNK / PAD | 1 / 2 / 0 / 10 | correct |
| `add_bos` / `add_eos` | true / false | chat template adds EOS itself |
| chat template | embedded Tekken `[INST]…[/INST]` + `{{- bos_token }}` | correct |
| `template_source` | `gguf_chat_template` | runtime uses embedded template |
| quantization | Q4_K_M (file_type 15), imatrix (`calibration_datav5.txt`) | valid, well-formed |
| GGUF parse | v3, 363 tensors, 38 KV pairs, header complete | no corruption detected |

Note: `ollama show --modelfile` prints `TEMPLATE {{ .Prompt }}`, but `/api/show` returns the
real Tekken template with `template_source: gguf_chat_template`. The `{{ .Prompt }}` line is an
artifact of how `show --modelfile` renders a GGUF-embedded template; the observed
system-injection behavior in `chat.py` (the `loop.last and system_message` branch) corroborates
that the `[INST]` template is actually applied.

## B. Runtime effective settings (from `~/.ollama/logs/server.log`)

- Default (no options): `repeat_last_n=64, repeat_penalty=1.000, frequency=0.0, presence=0.0, temp=0.8, top_p=0.9, top_k=40`.
- Production request, as applied:
  `repeat_last_n=4096, repeat_penalty=1.200, frequency_penalty=0.300, presence_penalty=0.600`.
  → `repeat_last_n=-1` is clamped to `num_ctx` (4096), i.e. the **whole context**.
- DRY: 3 × `invalid option provided` (`dry_multiplier`, `dry_base`, `dry_allowed_length`) per
  request; sampler always logs `dry_multiplier = 0.000`.

## C. Sampling ablation (fixed seed=42, exact captured conversation)

Identical outputs for `DEFAULT`, `DRY(.8,all1)`, and `DRY_EXTREME(x10)` (eval=94, chars=265,
ttr=0.76) — direct proof the DRY values have zero effect.

### Multi-seed incidence (seeds 1–8, num_predict=300)

`problematic` = `max_junk_run ≥ 3` OR `done_reason=length`.

| Condition | Options | problematic | avg TTR |
|---|---|---|---|
| DEFAULT | (ollama defaults) | **0/8** | 0.871 |
| PROD (production) | rp1.2, rln=-1, pres.6, freq.3, dry* | **3/8** (seeds 1,6,8) | 0.965 |
| RP_FULL | rp1.2, rln=-1 | 0/8 | 0.968 |
| PRES_FREQ | pres.6, freq.3 | 0/8 | 0.906 |
| MILD | rp1.1, rln256, pres.2, freq.1 | 0/8 | 0.929 |
| PROD_rln64 | PROD but rln=64 | **0/8** | 0.960 |
| PROD_rp10 | PROD but rp=1.0 | **0/8** | 0.907 |
| PROD_ctx8192 | PROD with num_ctx=8192 | **2/8** (runaway) | 0.972 |

Interpretation: neither factor alone reproduces degeneration at n=8, but the full stack does;
breaking either the full-context window (`rln64`) or the repeat penalty (`rp10`) eliminates it.
Larger `num_ctx` enlarges the `repeat_last_n=-1` window and increases runaway.

### Observed degeneration modes

- **Symbol/Unicode spam suffix** (PROD seed1), after a coherent start:
  `…♡•°*¯`18+ allowed content `¯*°⋅·₀₁₂►⁽⊂′∴·≠×¶¦”–’𝚋𝚛𝚗𝚐𝚞𝚖𝚎`, Greek alphabet run
  `∆θβγαΩδΣρλμσχψωζηξθφεΔ`, reversed alphabet, 12× zero-width space, then partial recovery.
  `𝚋𝚛𝚗𝚐𝚞𝚖𝚎` is Mathematical Alphanumeric (U+1D400–1D7FF) — the exact block the output guard flags.
- **Synonym-list logorrhea** (PROD_ctx8192 seed1): `…nihilistic optimistic` … until `num_predict`.
- **Gold/fraktur emoji tail** (PROD seed6): `♡♥👁🌙🖤✨😍🦇☠️⚰️𝕭𝖗𝖎𝖉`.
- **DEFAULT seed1** (contrast): one short coherent in-voice sentence, `done_reason=stop`.

Prior production logs show the same pattern at a higher rate (2–3/3 and ~2/4 problem runs when
unseeded), consistent with a stochastic tail event whose probability is raised by the penalty stack.

## D/E. Quantization and base-model comparison — not possible

- Only one model file exists: `TheDrummer_Rocinante-X-12B-v1-Q4_K_M.gguf`. No Q5_K_M/Q6_K/Q8_0
  and no underlying Mistral-Nemo base model are installed, and the task forbids rebuilding.
- The file parses cleanly and generates fluent text; corruption/quantization is not supported as
  the primary cause. Its contribution cannot be measured without a comparison file.

## Ranked hypotheses

1. **CONFIRMED — full-context repetition-penalty stack.** `repeat_penalty=1.2` over 4096 tokens
   + presence .6 + frequency .3 drives the model off-distribution → symbol spam and runaway.
2. **CONFIRMED — DRY config is inert.** Ollama 0.40.21 rejects all `dry_*` options.
3. **Ruled out — tokenizer/template/EOS mismatch.** Metadata and runtime template are correct.
4. **Secondary — generation length & context window.** Long runs expose tail degeneration; larger
   `num_ctx` worsens it via the `-1` repeat window. Not overflow.
5. **Low/unproven — Q4_K_M quantization and roleplay fine-tune sensitivity.** Same weights are
   0/8 degenerate under default sampling; no higher-precision/base file to compare.

## Recommended fixes (parameters only)

Replace the current production options in `nacremancer/language/llm.py` with a bounded, single-mechanism
anti-repetition config:

```python
options={
    "num_predict": 300,
    "num_ctx": 4096,
    "repeat_penalty": 1.1,      # was 1.2
    "repeat_last_n": 256,       # was -1 (→ full 4096-token context)
    "presence_penalty": 0.2,    # was 0.6
    "frequency_penalty": 0.1,   # was 0.3
    # drop dry_multiplier / dry_base / dry_allowed_length — ignored by this Ollama
}
```

- Do **not** use `repeat_last_n=-1` on this model; it applies the penalty to the whole prompt.
- Do not stack repeat + presence + frequency at high values; pick one primary mechanism.
- If DRY is genuinely wanted, upgrade Ollama to a build that accepts `dry_*` and verify in
  `server.log` that `dry_multiplier` is non-zero before relying on it.
- Keep the `output_guard` as a safety net, but it should not be the only defense.
- Optionally lower `num_predict` or add sentence-boundary stopping to shorten tail exposure;
  this masks symptoms, it does not fix the root cause.

## Remaining uncertainties

- Incidence is n=8 per condition; the production (unseeded) rate is likely higher and
  conversation-dependent. A larger sweep would tighten the estimate.
- The `show --modelfile` → `TEMPLATE {{ .Prompt }}` discrepancy is cosmetic; effective template
  was confirmed via `template_source` and observed behavior, but no direct rendered-prompt capture.
- Quantization and fine-tune contributions cannot be isolated without a Q5/Q6 or base-model file.
- DRY behavior in a supporting Ollama build was not tested.

## Artifacts

- `_roc_experiment.py`, `_roc_ablation.json` — one-at-a-time ablation (seed 42).
- `_roc_incidence.py`, `_roc_incidence.json`, `_roc_incidence.log` — 8-seed incidence study.
- Server-log evidence: `~/.ollama/logs/server*.log` (`invalid option provided`, sampler params).
