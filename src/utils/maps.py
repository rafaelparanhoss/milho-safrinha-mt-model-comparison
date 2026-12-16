"""Locate the seven maps in bit order. Keep standalone outputs separate."""
from pathlib import Path

from src.models.catalog import MODEL_ORDER, MODEL_SLUG
from src.utils.files import OUTPUTS


def state_maps(maps_dir: Path | None = None):
    paths = {}
    for model in MODEL_ORDER:
        slug = MODEL_SLUG[model]
        if maps_dir is None:
            folder = OUTPUTS / "inference" / slug / "mosaics/mt_clipped"
            path = folder / "attempt_001_milho_thr_0p50_mt.tif"
        else:
            path = maps_dir.resolve() / f"{slug}.tif"
        if not path.is_file():
            raise FileNotFoundError(path)
        paths[slug] = path.resolve()
    return paths
