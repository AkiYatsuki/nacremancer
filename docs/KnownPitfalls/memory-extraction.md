# Memory Extraction: Self-contained Facts & Entity Attribution

Probe: `scripts/eval/eval_memory_state.py --scenario history_disambiguation`
(model `my-rocinante`).

## Observation

When history introduces a third party and the current turn only uses a
pronoun, the model can attribute the fact to the speaker:

```text
HISTORY: User: My sister Mei is visiting next week.
CURRENT: User: She's allergic to peanuts, by the way.

model wrote: User is allergic to peanuts.
```

The history had a clear antecedent (`Mei`) but the extractor defaulted the
subject to `User` because `User` is the speaker. History alone is not enough;
the prompt must state the attribution rule.

## Rule (enforced in `build_memory_prompt`)

Extracted facts must preserve the correct subject.

- When CURRENT TURN uses pronouns or implicit subjects, resolve them using
  HISTORY **if there is a clear antecedent**.
- Explicitly name the resolved subject in the extracted content so the fact
  stands on its own.
- Do not assume the subject is User merely because User is the speaker.
- If the referent is ambiguous, do not guess or assign the information to
  User without evidence.

The rule is conditional: it does not require a name when no clear antecedent
exists, and does not force every fact to carry a named person.

## Benchmark coverage

`scripts/eval/eval_memory_state.py`:

| Scenario                     | Input                                          | Expected                                  |
| ---------------------------- | ---------------------------------------------- | ----------------------------------------- |
| `history_disambiguation`     | Mei in history, then "She's allergic"          | subject resolves to Mei                   |
| `entity_explicit_reference`  | Mei in history, then "She's allergic"          | content names Mei                         |
| `entity_ambiguous_reference` | Mei and Anna in history, then "She's allergic" | may abstain; must not guess Mei/Anna/User |
| `entity_first_person`        | "I'm allergic to peanuts."                     | correctly records User                    |

## Few-shot probe (local `my-rocinante`)

Added one example (Mei from HISTORY, "She's allergic" -> "User's sister
Mei is allergic to peanuts.") plus the line "The speaker and the subject
of a fact are not necessarily the same person." in `build_memory_prompt`.

| Scenario                     | Result                                                       |
| ---------------------------- | ------------------------------------------------------------ |
| `history_disambiguation`     | pass — wrote "User's sister Mei is allergic to peanuts."     |
| `entity_ambiguous_reference` | fail — still guessed Mei when both Mei and Anna were present |
| `entity_first_person`        | pass — wrote "User is allergic to peanuts."                  |

The few-shot fixes the clear-antecedent case but does not teach abstention
on ambiguity. P0 holds (never misattributes to User); this is a P1/P2
limitation of the current local model. Do not keep adding rules for ambiguity.
