from dataclasses import dataclass


@dataclass(frozen=True)
class SceneContext:
    description: str
    context: dict
