import asyncio

from brain.language.language import stream_sentences
from brain.system_one.feel import analyze
from voice.fish_audio.tag_formatting import tag_formatting


async def main():
    utterance = await stream_sentences("")
    feeling = analyze(
        utterance=utterance,
        scene="I breathe out, the curse slipping out before I can stop it. My hands automatically move to your wrists, not pushing away but holding on, my grip tightening.",
    )

    tag_formatting(feeling=feeling, text=utterance)


if __name__ == "__main__":
    asyncio.run(main())
