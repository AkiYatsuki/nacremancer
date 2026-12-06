# 7. Distinguish persona (character card) from scene (objective situation)

Both currently live hardcoded in `chat.py` and both mention Ani, which hides the
difference:

- `persona/persona.md` → **character card**, seed for the conversation LLM.
- `SCENE` → **objective scene**, input to System One.

They belong to different modules with different owners. Keep them separate.
