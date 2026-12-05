from brain.contracts import Feeling


def tag_formatting(feeling: Feeling, text: str) -> str:
    joined_emotions = " and ".join(feeling.emotions)
    tagged = f"[{joined_emotions}][{feeling.delivery}]{text}"
    print(tagged)
    return tagged
