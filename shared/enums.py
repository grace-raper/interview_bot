from enum import Enum


class Rating(Enum):
    EXCEEDS = 5
    MEETS = 4
    APPROACHING = 3
    BELOW = 2
    ABSENT = 1


RATING_MAP: dict[str, Rating] = {r.name: r for r in Rating}


class Recommendation(Enum):
    STRONG_PROCEED = "strong_proceed"
    PROCEED = "proceed"
    HOLD = "hold"
    REJECT = "reject"
