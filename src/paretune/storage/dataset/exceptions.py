from dataclasses import dataclass


class StrictDatasetError(Exception):
    pass


@dataclass
class UnableToValidateError(StrictDatasetError):
    missing_features: list[str]
    unexpected_features: list[str]

    def __str__(self) -> str:
        return (
            f"Unable to validate dataset. "
            f"Missing features: {', '.join(self.missing_features)}. "
            f"Unexpected features: {', '.join(self.unexpected_features)}."
        )
