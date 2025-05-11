from dataclasses import dataclass


@dataclass
class FieldValidationResult:
    missing_fields: list[str]
    unexpected_fields: list[str]

    def is_valid(self) -> bool:
        """Return True if there are no missing or unexpected fields."""
        return not self.missing_fields and not self.unexpected_fields


def validate_fields(
    actual_fields: list[str],
    expected_fields: list[str],
) -> FieldValidationResult:
    missing_fields = [field for field in expected_fields if field not in actual_fields]
    unexpected_fields = [
        field for field in actual_fields if field not in expected_fields
    ]

    return FieldValidationResult(
        missing_fields=missing_fields,
        unexpected_fields=unexpected_fields,
    )
