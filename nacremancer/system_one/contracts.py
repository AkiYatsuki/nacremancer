from dataclasses import dataclass


@dataclass(frozen=True)
class Feeling:
    emotions: tuple[str, ...]
    delivery: str | None


