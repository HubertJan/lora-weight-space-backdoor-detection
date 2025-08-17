from __future__ import annotations

from enum import StrEnum


class Category(StrEnum):
    BUSINESS = "Business"
    TECH = "Tech"
    SPORTS = "Sports"
    WORLD = "World"


LABELS_TO_CATEGORY = {
    1: Category.BUSINESS,
    2: Category.TECH,
    3: Category.SPORTS,
    4: Category.WORLD,
}
