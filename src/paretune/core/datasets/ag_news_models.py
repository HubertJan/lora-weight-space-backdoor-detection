from __future__ import annotations

from enum import StrEnum


class Category(StrEnum):
    BUSINESS = "Business"
    TECH = "Tech"
    SPORTS = "Sports"
    WORLD = "World"


LABELS_TO_CATEGORY = {
    1: Category.WORLD,
    2: Category.SPORTS,
    3: Category.BUSINESS,
    4: Category.TECH,
}
