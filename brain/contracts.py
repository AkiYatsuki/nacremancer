from dataclasses import dataclass


@dataclass(frozen=True)
class Feeling:
    emotions: tuple[str, ...]
    delivery: str | None


@dataclass(frozen=True)
class TaggedUtterance:
    sequence: int
    text: str
    feeling: Feeling
