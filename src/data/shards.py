from pathlib import Path
from typing import Any
from src.utils.files import resolve_path


def list_shard_sources(root: Path, sources: list[dict[str, Any]], limit: int | None = None, *, require_each: bool = True) -> list[Path]:
    paths: list[Path] = []
    for source in sources:
        directory = resolve_path(root, source["path"])
        pattern = str(source.get("pattern", "*.npz"))
        found = sorted(directory.glob(pattern))
        if require_each and not found:
            raise FileNotFoundError(f"No shards match: {directory / pattern}")
        paths.extend(found)
    if limit is not None:
        paths = paths[:limit]
    if not paths:
        raise FileNotFoundError("No shards resolved from configured sources.")
    return paths
