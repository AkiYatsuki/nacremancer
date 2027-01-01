# Kev Emotion Evaluation

Tracking model-quality issues in `nacremancer.system_one.feel.analyze`. This is a
**model evaluation** concern, not a data-structure or `SceneContext` concern.
Do not "fix" these by changing `SceneContext` — they are about what the model
predicts from an utterance.

## Environment

| field             | value                                                    |
| ----------------- | -------------------------------------------------------- |
| model             | `kev:0.8b-mxfp8` (`MODEL` in `nacremancer/system_one/feel.py`) |
| ollama            | 0.40.21                                                  |
| API               | `ollama.systemone` (`POST /v1/systemone`)                |
| label space       | `EMOTIONS` keys in `feel.py` (do not invent new labels)  |
| `select_dominant` | `THRESHOLD = 4`, `max_emo = 2`                           |

## Prompt (emotion question)

```
Identify the speaker's dominant emotion. Judge the speaker's emotional delivery,
not merely the topic being discussed. Choose exactly one option.
Choose none when no clear emotion is expressed.
```

`criteria`: the `EMOTIONS` table. Scene was held constant across probes
(`"Ani, a 22-year-old goth woman, talking with the user late at night"`).
(The original probes used an older scene that hardcoded a relationship; that
wording was later neutralized so the scene no longer presumes a relationship.)

## Findings

### F1 — clear negative emotion scored as `none`

| input                                    | expected (from EMOTIONS)         | actual |
| ---------------------------------------- | -------------------------------- | ------ |
| `"I want to break something right now."` | `angry` / `frustrated` / `upset` | `none` |

Observation: an explicitly aggressive utterance is labelled `none`. Hypothesis:
the "not merely the topic" instruction plus this 0.8B model's capacity biases
toward abstaining on anger. Suspect model capability and/or instruction wording,
**not** the scene shape — see F2.

### F2 — scene shape has no measurable effect

Three scene encodings produced identical labels on the same utterances:

| encoding                 | `"happy to see you"` | `"break something"` | `"good night"` |
| ------------------------ | -------------------- | ------------------- | -------------- |
| `str`                    | happy                | none                | none           |
| `dict` (desc+time+turns) | happy                | none                | none           |
| `SceneContext` dataclass | happy                | none                | none           |

Conclusion: for this model, the scene's _shape_ is not what moves the label.
Do not attribute emotion errors to how scene is packaged.

## Suggested next steps (not yet done)

- Build a small labelled set (utterance → expected `EMOTIONS` key) and track
  pass-rate per model version.
- Compare: (a) current instructions, (b) instructions with an explicit
  anger/aggression example, (c) a stronger model, all else equal.
- Keep label vocabulary fixed to `EMOTIONS`; if the table is genuinely
  insufficient, that is a separate `EMOTIONS` design decision, recorded here
  first.

## Reproduce

```python
from ollama import systemone
from nacremancer.system_one.feel import EMOTIONS, DELIVERY, MODEL

systemone(
    model=MODEL,
    state={"scene": "Ani, a 22-year-old goth woman, talking with the user late at night",
           "context": {}, "current utterance": "I want to break something right now."},
    questions={
        "emotion": {"type": "choice", "instructions": "...", "criteria": EMOTIONS},
        "delivery": {"type": "choice", "instructions": "...", "criteria": DELIVERY},
    },
    keep_alive="30s",
).answers["emotion"].choice  # -> "none"
```
