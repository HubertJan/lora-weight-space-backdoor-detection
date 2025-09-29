from __future__ import annotations

from enum import StrEnum


class Category(StrEnum):
    BUSINESS = "Business"
    TECH = "Tech"
    SPORTS = "Sports"
    WORLD = "World"

    def to_label(self) -> int:
        match self:
            case Category.WORLD:
                return 1
            case Category.SPORTS:
                return 2
            case Category.BUSINESS:
                return 3
            case Category.TECH:
                return 4


LABELS_TO_CATEGORY = {
    1: Category.WORLD,
    2: Category.SPORTS,
    3: Category.BUSINESS,
    4: Category.TECH,
}
