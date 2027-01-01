# Fish Audio — Emotion & Delivery Guide

Inline `[tag]` cues. Compose per-sentence, layer tags for nuance, don't narrate mechanics.

```EBNF
line        := (cue)* text (cue | text)*
cue         := "[" modifier* tag "]"        ; lowercase, space in `[break]`-style is literal
modifier    := "slightly" | "very" | "a bit" | "extremely" | ...   ; free text, not fixed lexicon
tag         := emotion | tone | effect | special
```

## 1. Core rules

| #   | Rule                                                                                         |
| --- | -------------------------------------------------------------------------------------------- |
| R1  | Tags are square-bracket, lowercase, inline: `[happy]`, `[in a hurry tone]`.                  |
| R2  | Emotion tags are **sentence-scoped**. Default placement: start of sentence.                  |
| R3  | Tone markers and sound effects: **anywhere** in the line.                                    |
| R4  | Bracket content is **free natural language**, not a closed set: `[warm and happy]` is valid. |
| R5  | Layer multiple tags for compound delivery: `[sad][whispering] ...`.                          |
| R6  | Intensity = descriptive modifier inside the tag: `[slightly sad]`, `[extremely angry]`.      |
| R7  | One emotion per turn of mood. Changing mood = changing tag.                                  |
| R8  | Tags are for the _speaker's_ delivery, not for describing scene action in prose.             |

```text
CORRECT   [happy] What a wonderful day!
CORRECT   What a [warm and happy] wonderful day!
CORRECT   [sad][whispering] I miss you so much.
WRONG     I am happy today.            ; mood narrated in text, not tagged
```

## 2. Emotion tags

### 2.1 Basic (24)

| Tag             | Meaning                 | Typical context           |
| --------------- | ----------------------- | ------------------------- |
| `[happy]`       | cheerful, upbeat        | good news, greeting       |
| `[sad]`         | melancholic, downcast   | sympathy, bad news        |
| `[angry]`       | frustrated, aggressive  | complaint, warning        |
| `[excited]`     | energetic, enthusiastic | announcement, celebration |
| `[calm]`        | peaceful, relaxed       | instruction, meditation   |
| `[nervous]`     | anxious, uncertain      | disclaimer, apology       |
| `[confident]`   | assertive, self-assured | presentation, pitch       |
| `[surprised]`   | shocked, amazed         | reaction, discovery       |
| `[satisfied]`   | content, pleased        | confirmation, review      |
| `[delighted]`   | very pleased, joyful    | celebration, compliment   |
| `[scared]`      | frightened, fearful     | warning, horror           |
| `[worried]`     | concerned, troubled     | concern, question         |
| `[upset]`       | disturbed, distressed   | complaint, problem        |
| `[frustrated]`  | annoyed, exasperated    | tech issue, delay         |
| `[depressed]`   | very sad, hopeless      | serious topic             |
| `[empathetic]`  | understanding, caring   | support, counseling       |
| `[embarrassed]` | ashamed, awkward        | apology, mistake          |
| `[disgusted]`   | repelled, revolted      | negative review           |
| `[moved]`       | emotionally touched     | heartfelt moment          |
| `[proud]`       | accomplished, satisfied | achievement, praise       |
| `[relaxed]`     | at ease, casual         | casual chat               |
| `[grateful]`    | thankful, appreciative  | thanks                    |
| `[curious]`     | inquisitive, interested | question, exploration     |
| `[sarcastic]`   | ironic, mocking         | humor, criticism          |

### 2.2 Advanced (25)

| Tag               | Meaning                  | Typical context        |
| ----------------- | ------------------------ | ---------------------- |
| `[disdainful]`    | contemptuous, scornful   | criticism, rejection   |
| `[unhappy]`       | discontent, dissatisfied | complaint, feedback    |
| `[anxious]`       | very worried, uneasy     | urgent matter          |
| `[hysterical]`    | uncontrollably emotional | extreme reaction       |
| `[indifferent]`   | uncaring, neutral        | neutral response       |
| `[uncertain]`     | doubtful, unsure         | speculation, question  |
| `[doubtful]`      | skeptical, questioning   | disbelief              |
| `[confused]`      | puzzled, perplexed       | clarification request  |
| `[disappointed]`  | let down, dissatisfied   | unmet expectation      |
| `[regretful]`     | sorry, remorseful        | apology, mistake       |
| `[guilty]`        | culpable, responsible    | confession, apology    |
| `[ashamed]`       | deeply embarrassed       | serious mistake        |
| `[jealous]`       | envious, resentful       | comparison             |
| `[envious]`       | wanting what others have | admiration with desire |
| `[hopeful]`       | optimistic about future  | future plan            |
| `[optimistic]`    | positive outlook         | encouragement          |
| `[pessimistic]`   | negative outlook         | warning, doubt         |
| `[nostalgic]`     | longing for the past     | memory, story          |
| `[lonely]`        | isolated, alone          | emotional content      |
| `[bored]`         | uninterested, weary      | disinterest            |
| `[contemptuous]`  | showing contempt         | strong criticism       |
| `[sympathetic]`   | showing sympathy         | condolence             |
| `[compassionate]` | showing deep care        | support, help          |
| `[determined]`    | resolved, decided        | goal, commitment       |
| `[resigned]`      | accepting defeat         | giving up              |

### 2.3 Selection guide

| Need                       | Pick                                                                                       |
| -------------------------- | ------------------------------------------------------------------------------------------ |
| mild ↔ strong, same family | `[worried]` → `[anxious]`; `[sad]` → `[depressed]`; `[angry]` → `[frustrated]` / `[upset]` |
| approach vs. avoidance     | `[happy] [excited] [hopeful]` vs. `[sad] [worried] [scared]`                               |
| care for listener          | `[empathetic] [sympathetic] [compassionate]` (counsel / condolence / active help)          |
| self-directed negativity   | `[embarrassed] [ashamed] [guilty] [regretful]` (awkward → deep → responsible → sorry)      |
| high-energy extremes       | `[excited] [delighted] [hysterical]`                                                       |
| low-energy flat            | `[calm] [relaxed] [indifferent] [bored] [resigned]`                                        |

## 3. Tone markers (6)

Shape volume / intensity / emphasis. Placement: anywhere.

| Tag                 | Effect                  | Use when                |
| ------------------- | ----------------------- | ----------------------- |
| `[in a hurry tone]` | rushed, urgent          | time-sensitive info     |
| `[shouting]`        | loud, calling out       | getting attention       |
| `[screaming]`       | very loud, panicked     | emergency, fear         |
| `[whispering]`      | very soft, secretive    | secret, quiet scene     |
| `[soft tone]`       | gentle, quiet           | comfort, lullaby        |
| `[emphasis]`        | stress next word/phrase | highlighting a key word |

`[emphasis]` binds to the **following** word or phrase:

```text
This is [emphasis] really important.
```

## 4. Audio effects (11)

Insert a tag plus optional suggested onomatopoeia text.

| Tag               | Sound                       | Suggested text |
| ----------------- | --------------------------- | -------------- |
| `[laughing]`      | full laughter               | `Ha, ha, ha`   |
| `[chuckling]`     | light laugh                 | `Heh, heh`     |
| `[sobbing]`       | heavy crying                | optional       |
| `[crying loudly]` | intense crying              | optional       |
| `[sighing]`       | relief / frustration exhale | `sigh`         |
| `[groaning]`      | frustration sound           | `ugh`          |
| `[panting]`       | out of breath               | `huff, puff`   |
| `[gasping]`       | sharp intake                | `gasp`         |
| `[yawning]`       | tired sound                 | `yawn`         |
| `[snoring]`       | sleep sound                 | `zzz`          |
| `[clear throat]`  | throat clearing             | `ahem`         |

Natural expressions (`Ha,ha,ha`) also work without a tag.

## 5. Special effects (5)

Ambience and pacing.

| Tag                     | Effect               |
| ----------------------- | -------------------- |
| `[audience laughing]`   | crowd laughing       |
| `[background laughter]` | ambient laughter     |
| `[crowd laughing]`      | large group laughing |
| `[break]`               | brief pause          |
| `[long-break]`          | extended pause       |

## 6. Composition patterns

### 6.1 Layering

```text
[sad][whispering] I miss you so much.
[angry][shouting] Get out of here now!
[excited][laughing] We won! Ha ha!
```

### 6.2 Emotional arc (one tag per beat, ascending or descending)

```text
[happy] I got the promotion!
[uncertain] But... it means relocating.
[sad] I'll miss everyone here.
[hopeful] Though it's a great opportunity.
[determined] I'm going to make it work!
```

### 6.3 Ambience

```text
The comedy show was amazing [audience laughing]
Everyone was having fun [background laughter]
The crowd loved it [crowd laughing]
```

### 6.4 Intensity

```text
[slightly sad] I'm a bit disappointed.
[very excited] This is absolutely amazing!
[extremely angry] This is unacceptable!
```

## 7. Constraints & gotchas

| Do                                      | Don't                                                |
| --------------------------------------- | ---------------------------------------------------- |
| Start sentence with the emotion tag     | Bury the mood in the middle of a clause              |
| Use free-form brackets when no tag fits | Invent tags in non-English / other case              |
| Re-tag when the mood changes            | Assume the previous tag carries to the next sentence |
| Keep onomatopoeia near its tag          | Stack >2–3 tags for one short line                   |
| Pair emotion + at most one tone marker  | Combine contradictory tags: `[happy][sad]`           |
