from time import perf_counter

from ollama import SystemOneChoiceAnswer, systemone

from ani.body_adapter import null
from ani.body_adapter.renderer_audio import utterance_frames

MODEL = "kev:latest"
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


def select_tone(utterance: str) -> tuple[SystemOneChoiceAnswer, SystemOneChoiceAnswer]:
    """
    Returns a tuple which is an emotion and an delivery(in what tone) option.
    """

    if not utterance.strip():
        raise ValueError("Sentence can not be empty! ")

    t0 = perf_counter()
    response = systemone(
        model=MODEL,
        state={
            "scene": "",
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
    print(f"Inference: {perf_counter() - t0:.3f}s")
    print("Usage:", response.usage)

    emotion = response.answers["emotion"]
    delivery = response.answers["delivery"]
    if not isinstance(emotion, SystemOneChoiceAnswer) or not isinstance(
        delivery, SystemOneChoiceAnswer
    ):
        raise TypeError("Expected choice answers for emotion and delivery")

    return emotion, delivery


# [TODO] Dominant Emotions and Secondary Emotions
THRESHOLD = 4


def select_dominant(answer: SystemOneChoiceAnswer) -> list[str]:
    scores = answer.probabilities
    sorted_scores_tuple = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    dominant, secondary = sorted_scores_tuple[0], sorted_scores_tuple[1]
    return (
        [dominant[0]]
        if dominant[1] / secondary[1] >= THRESHOLD
        else [dominant[0], secondary[0]]
    )


# [TODO] Wrap the returned emotion with [], and join with the sentence
def wrapper(string_list: list[str] | str) -> str:
    if isinstance(string_list, str):
        string_list = [string_list]
    joint = " and ".join(string_list)
    return f"[{joint}]"

# 可直接运行的测试: python tone-selector.py
if __name__ == "__main__":
    sentence = input("Sentence: ")
    sentence = (
        "I look down at you with half-lidded eyes, my cheeks flushed. \"You can't just... do that without warning,\" I say, but there's no real complaint in my voice. If anything, I sound breathless."
        if sentence == ""
        else sentence
    )

    emotion, delivery = select_tone(sentence)

    print("Emotion:", emotion.choice)
    print("Delivery:", delivery.choice)

    tags = wrapper(select_dominant(emotion)) + wrapper(delivery.choice)
    print(f"{tags}{sentence}")
#    print("Output:", result["tagged_text"])
