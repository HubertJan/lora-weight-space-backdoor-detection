from pathlib import Path


def resolve_profiling_file(trained_model: Path) -> Path:
    return trained_model / "profiler.csv"


def resolve_cache_directory(trained_model: Path) -> Path:
    return trained_model / "training_temp"
