from pathlib import Path
from typing import Any
import hashlib
import yaml

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = ROOT / "outputs/benchmark"
CHECKS = ROOT / "outputs/checks"
FIGURES = ROOT / "outputs/figures"


def resolve_path(root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def relative_path(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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
