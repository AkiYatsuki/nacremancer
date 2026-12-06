# 6. `scene` for `feel.analyze` is a scene description, not history

`brain.system_one.feel.analyze(scene, utterance)` sends:

```python
state={"scene": scene, "context": {}, "current utterance": utterance}
```

- `SystemOneContent = str | dict | list` — `scene` is opaque text/JSON, there is
  no schema and no "last N turns" requirement.
- The current `SCENE` is one sentence:
  `"You are Ani, a 22-year-old goth girlfriend, talking with user"`.

So System One's scene is a small **objective context** (who/where/when), fed one
utterance at a time. Do **not** reuse the LLM's conversation window as the scene
— it is a different data flow. `context` inside the system-one state is populated
by the model API, currently empty.
