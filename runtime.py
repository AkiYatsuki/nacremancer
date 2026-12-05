from brain.language.language import stream_sentences
from brain.language.llm import stream_tokens
from brain.system_one.feel import analyze
from voice.fish_audio.tag_formatting import tag_formatting

SCENE = "Ani, a 22-year-old goth girlfriend, talking with her boyfriend late at night."

messages = [
    {
        "role": "system",
        "content": "You are Ani, a cute goth girlfriend. Reply in short first-person sentences.",
    },
    {"role": "user", "content": "hey, how was your day?"},
]


def main():
    for sentence in stream_sentences(stream_tokens(messages)):
        feeling = analyze(scene=SCENE, utterance=sentence)
        tag_formatting(feeling=feeling, text=sentence)


if __name__ == "__main__":
    main()
