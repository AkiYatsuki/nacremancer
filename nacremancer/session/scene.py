from dataclasses import dataclass


@dataclass(frozen=True)
class SceneContext:
    """Objective snapshot of "what is going on now" for System One.

    ``who`` is the subject id of the person the persona is talking to (the relationship
    ``target_id``); ``description`` is the abstract of the situation. Keeping
    ``who`` here lets ``feel.analyze`` and ``notice`` read the same snapshot
    instead of threading the id separately.
    """

    description: str
    who: str | None = None
    context: dict | None = None
