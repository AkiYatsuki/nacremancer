from time import perf_counter

from ollama import SystemOneChoiceAnswer, systemone

from nacremancer.system_one.contracts import Feeling
from nacremancer.config import SYSTEM_ONE_MODEL
from nacremancer.timing import stamp

EMOTIONS = {
    "none": "No clearly identifiable emotion. Use no emotion tag.",
    # Basic emotions
    "happy": "Cheerful, upbeat.",
    "sad": "Melancholic, downcast.",
    "angry": "Frustrated or aggressive.",
    "excited": "Energetic, enthusiastic.",
    "calm": "Peaceful, composed.",
    "nervous": "Anxious, uncertain.",
    "confident": "Assertive, self-assured.",
    "surprised": "Shocked, amazed.",
    "satisfied": "Content, pleased.",
    "delighted": "Very pleased, joyful.",
    "scared": "Frightened, fearful.",
    "worried": "Concerned, troubled.",
    "upset": "Disturbed, distressed.",
    "frustrated": "Annoyed, exasperated.",
    "depressed": "Very sad, hopeless.",
    "empathetic": "Understanding, caring.",
    "embarrassed": "Ashamed, awkward.",
    "disgusted": "Repelled, revolted.",
    "moved": "Emotionally touched.",
    "proud": "Accomplished, satisfied.",
    "relaxed": "At ease, casual.",
    "grateful": "Thankful, appreciative.",
    "curious": "Inquisitive, interested.",
    "sarcastic": "Ironic, mocking.",
    # Advanced emotions
    "disdainful": "Contemptuous, scornful.",
    "unhappy": "Discontent, dissatisfied.",
    "anxious": "Very worried, uneasy.",
    "hysterical": "Uncontrollably emotional.",
    "indifferent": "Uncaring, neutral.",
    "uncertain": "Doubtful, unsure.",
    "doubtful": "Skeptical, questioning.",
    "confused": "Puzzled, perplexed.",
    "disappointed": "Let down, dissatisfied.",
    "regretful": "Sorry, remorseful.",
    "guilty": "Feeling responsible for wrongdoing.",
    "ashamed": "Deeply embarrassed.",
    "jealous": "Envious, resentful.",
    "envious": "Wanting what someone else has.",
    "hopeful": "Optimistic about the future.",
    "optimistic": "Positive outlook.",
    "pessimistic": "Negative outlook.",
    "nostalgic": "Longing for the past.",
    "lonely": "Isolated, alone.",
    "bored": "Uninterested, weary.",
    "contemptuous": "Showing contempt.",
    "sympathetic": "Showing sympathy.",
    "compassionate": "Showing deep care.",
    "determined": "Resolved, decided.",
    "resigned": "Accepting defeat.",
}
# Question 2: Delivery
DELIVERY = {
    "none": "No clearly identifiable special vocal delivery.",
    "in a hurry tone": "Rushed, urgent delivery.",
    "shouting": "Loud, calling out.",
    "screaming": "Extremely loud, panicked delivery.",
    "whispering": "Very quiet, whispering.",
    "soft tone": "Gentle, quiet delivery.",
}
THRESHOLD = 4


def analyze(scene, utterance: str) -> Feeling:
    """
    Analyze emotion and vocal delivery.
    """
    if not utterance.strip():
        raise ValueError("Sentence can not be empty! ")

    t0 = perf_counter()
    response = systemone(
        model=SYSTEM_ONE_MODEL,
        state={
            "scene": scene,
            "context": {},
            "current utterance": utterance,
        },
        questions={
            "emotion": {
                "type": "choice",
                "instructions": (
                    "Identify the speaker's dominant emotion. "
                    "Judge the speaker's emotional delivery, "
                    "not merely the topic being discussed. "
                    "Choose exactly one option. "
                    "Choose none when no clear emotion is expressed."
                ),
                "criteria": EMOTIONS,
            },
            "delivery": {
                "type": "choice",
                "instructions": (
                    "Identify the speaker's vocal delivery style. "
                    "Choose one only when clearly supported by "
                    "the sentence. Do not confuse emotion with "
                    "volume or speaking style. Otherwise choose none."
                ),
                "criteria": DELIVERY,
            },
        },
        keep_alive="30m",
    )

    stamp(f"kev_inference (usage={response.usage})", since=t0)

    emotion = response.answers["emotion"]
    delivery = response.answers["delivery"]

    # 收窄type
    if not isinstance(emotion, SystemOneChoiceAnswer) or not isinstance(
        delivery, SystemOneChoiceAnswer
    ):
        raise TypeError("Expected choice answers for emotion and delivery")

    dom_emotions = select_dominant(emotion)
    feeling = Feeling(emotions=dom_emotions, delivery=delivery.choice)
    return feeling


def select_dominant(answer: SystemOneChoiceAnswer, max_emo: int = 2) -> tuple[str, ...]:
    """
    Pick the dominant emotion(s) from a choice answer.

    Ranks the answer's probabilities high-to-low, then walks the top
    ``max_emo`` candidates, comparing each score with the next. The first
    time the score/next ratio reaches ``THRESHOLD`` (or the next score is 0),
    the walk stops and the emotions collected so far are returned. This
    treats everything past the gap as negligible.

    Args:
        answer: System-one choice answer carrying per-option probabilities.
        max_emo: Upper bound on how many emotions to consider (at least 1).

    Returns:
        The selected emotion labels, most probable first; length 1..max_emo.
    """
    scores = answer.probabilities
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    keep = ranked[: max(1, max_emo)]
    selected = []
    for i, (name, score) in enumerate(keep):
        selected.append(name)
        nxt = keep[i + 1][1] if i + 1 < len(keep) else 0.0
        if nxt == 0.0 or score / nxt >= THRESHOLD:
            break
    return tuple(selected)
