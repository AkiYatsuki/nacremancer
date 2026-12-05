from brain.contracts import Feeling


def tag_formatting(feeling: Feeling, text: str):
    joined_emotions = " and ".join(feeling.emotions)
    print(f"[{joined_emotions}][{feeling.delivery}]{text}")
