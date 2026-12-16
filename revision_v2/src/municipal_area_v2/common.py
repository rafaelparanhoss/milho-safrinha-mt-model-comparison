from __future__ import annotations

import json
import hashlib
import math
import platform
import re
import sys
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import yaml
from pyproj import CRS, Transformer


MODEL_ORDER = [
    "U-Net 2D",
    "U-Net++",
    "DeepLabV3+",
    "FCN/VGG",
    "HRNet Lite",
    "Random Forest",
    "XGBoost",
]

MODEL_COLORS = {
    "U-Net 2D": "#E3C541",
    "U-Net++": "#4C4AD4",
    "DeepLabV3+": "#D94A4A",
    "FCN/VGG": "#D975D6",
    "HRNet Lite": "#4EAE54",
    "Random Forest": "#B8B8B8",
    "XGBoost": "#777277",
}

MODEL_SLUG = {
    "U-Net 2D": "unet2d",
    "U-Net++": "unetpp",
    "DeepLabV3+": "deeplabv3plus",
    "FCN/VGG": "fcn_vgg",
    "HRNet Lite": "hrnet_lite",
    "Random Forest": "random_forest",
    "XGBoost": "xgboost",
}

PAM_STATE_AREA_HA = 7_357_929.0
TILE_RE = re.compile(r"(x-?\d+p\d+_y-?\d+p\d+)", re.IGNORECASE)
TILE_COORD_RE = re.compile(r"x(-?\d+)p(\d+)_y(-?\d+)p(\d+)", re.IGNORECASE)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def output_dir(root: Path) -> Path:
    path = root / "revision_v2/experiment_v2/results/municipal_area"
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_config_path(root: Path) -> Path:
    return root / "revision_v2/experiment_v2/configs/municipal_area_review_config.yaml"


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        yaml.safe_dump(json_safe(payload), handle, sort_keys=False, allow_unicode=True)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_safe(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_Sem registros._"
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        values = []
        for value in row:
            if pd.isna(value):
                values.append("")
            elif isinstance(value, float):
                values.append(f"{value:.4f}")
            else:
                values.append(str(value).replace("|", "\\|"))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def tile_key(path: Path) -> str:
    match = TILE_RE.search(path.stem)
    if not match:
        raise ValueError(f"Spatial tile key not found in filename: {path.name}")
    return match.group(1).lower()


def tile_nominal_bounds(key: str) -> tuple[float, float, float, float]:
    match = TILE_COORD_RE.fullmatch(key)
    if not match:
        raise ValueError(f"Invalid tile key: {key}")
    x_sign = -1 if match.group(1).startswith("-") else 1
    y_sign = -1 if match.group(3).startswith("-") else 1
    x = float(match.group(1)) + x_sign * float(f"0.{match.group(2)}")
    y = float(match.group(3)) + y_sign * float(f"0.{match.group(4)}")
    return x, y, x + 1.0, y + 1.0


def threshold_label(threshold: float) -> str:
    return f"{threshold:.2f}".replace(".", "p")


def environment_versions() -> dict[str, str]:
    import matplotlib
    import pyproj
    import scipy
    import shapely

    return {
        "python": platform.python_version(),
        "geopandas": gpd.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "rasterio": rasterio.__version__,
        "scipy": scipy.__version__,
        "matplotlib": matplotlib.__version__,
        "shapely": shapely.__version__,
        "pyproj": pyproj.__version__,
        "pyyaml": yaml.__version__,
    }


def load_municipal_reference(root: Path) -> gpd.GeoDataFrame:
    source = root / "data/v3/vector/MT_Join_2023.shp"
    if not source.exists():
        raise FileNotFoundError(source)
    municipalities = gpd.read_file(source).reset_index(drop=True)
    required = {"NM_MUN", "mt_join_ar", "geometry"}
    missing_fields = required - set(municipalities.columns)
    if missing_fields:
        raise KeyError(f"Required 2023 municipal fields not found: {sorted(missing_fields)}")
    if len(municipalities) != 141:
        raise ValueError(f"Expected 141 municipalities for 2023, found {len(municipalities)}")
    if municipalities["NM_MUN"].duplicated().any():
        raise ValueError("Municipality names are not unique in the 2023 source.")
    names = set(municipalities["NM_MUN"].astype(str))
    required_names = {"Rondolândia", "Sorriso", "Nova Ubiratã"}
    if "Boa Esperança do Norte" in names or not required_names.issubset(names):
        raise ValueError("The municipal source failed the mandatory 2023 territorial gate.")
    if municipalities.geometry.isna().any() or municipalities.geometry.is_empty.any():
        raise ValueError("The 2023 municipal source contains missing or empty geometries.")
    municipalities["municipality_code"] = pd.Series(pd.NA, index=municipalities.index, dtype="string")
    municipalities["municipality_name"] = municipalities["NM_MUN"].astype(str)
    municipalities["municipality_key"] = municipalities["municipality_name"]
    municipalities["pam_planted_area_ha"] = pd.to_numeric(municipalities["mt_join_ar"], errors="coerce")
    values = municipalities["pam_planted_area_ha"]
    municipalities["pam_value_status"] = np.select(
        [values.isna(), values.lt(0), values.eq(0), values.gt(0)],
        ["missing", "invalid", "valid_zero", "valid_positive"],
        default="invalid",
    )
    municipalities["geometry_valid"] = municipalities.geometry.is_valid
    municipalities["geometry_area"] = municipalities.to_crs("ESRI:102033").geometry.area / 10000.0
    municipalities["_zone_id"] = np.arange(1, len(municipalities) + 1, dtype="int32")
    municipalities["notes"] = ""
    return municipalities


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def scenario_thresholds(root: Path) -> dict[str, dict[str, float]]:
    config = load_yaml(default_config_path(root))
    scenarios = config.get("scenarios", {})
    if set(scenarios) != {"A_fixed_0p50"}:
        raise ValueError("Revision V2 municipal analysis is restricted to the fixed 0.50 scenario.")
    fixed = scenarios["A_fixed_0p50"]
    if set(fixed) != set(MODEL_ORDER) or any(float(value) != 0.50 for value in fixed.values()):
        raise ValueError("Revision V2 municipal scenario must contain all models at threshold 0.50.")
    return {"A_fixed_0p50": {model: float(value) for model, value in fixed.items()}}


def threshold_audit_models(root: Path) -> dict[str, dict[str, Any]]:
    config = load_yaml(default_config_path(root))
    models = config.get("models", {})
    if set(models) != set(MODEL_ORDER):
        raise ValueError("Revision V2 municipal config must contain the seven canonical models.")
    for model, info in models.items():
        directory = require_v2_result(root, root / info["probability_dir"])
        expected = (root / "revision_v2/experiment_v2/inference" / MODEL_SLUG[model] / "probability").resolve()
        if directory != expected:
            raise ValueError(f"Non-V2 probability source rejected for {model}: {directory}")
    return models


def require_v2_result(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    # Check against the lexical V2 root as well, so junctions cannot redirect to V1.
    allowed = root.resolve() / "revision_v2/experiment_v2"
    if not resolved.is_relative_to(allowed):
        raise ValueError(f"Non-V2 model result rejected: {path} -> {resolved}")
    return resolved


def validate_municipal_rows(root: Path, frame: pd.DataFrame) -> None:
    models = threshold_audit_models(root)
    if set(frame["model"]) != set(MODEL_ORDER):
        raise ValueError("Municipal rows must contain the seven V2 models.")
    if not frame["threshold"].eq(0.50).all() or not frame["scenario"].eq("A_fixed_0p50").all():
        raise ValueError("Only the fixed 0.50 municipal scenario is allowed.")
    reference = load_municipal_reference(root).set_index("municipality_key")
    for model, group in frame.groupby("model"):
        if len(group) != 141 or group["municipality_key"].duplicated().any():
            raise ValueError(f"Invalid municipal coverage: {model}")
        expected = require_v2_result(root, root / models[model]["probability_dir"])
        for source in group["probability_source"].unique():
            if require_v2_result(root, Path(source)) != expected:
                raise ValueError(f"Wrong model probability source: {model}")
        local = group.set_index("municipality_key").sort_index()
        original = reference.sort_index()
        if not local.index.equals(original.index):
            raise ValueError(f"Municipal keys differ from original PAM reference: {model}")
        if not np.allclose(local["pam_planted_area_ha"].to_numpy(dtype=float),
                           original["pam_planted_area_ha"].to_numpy(dtype=float), equal_nan=True):
            raise ValueError(f"PAM reference values changed: {model}")
        if not np.array_equal(local["pam_value_status"].to_numpy(), original["pam_value_status"].to_numpy()):
            raise ValueError(f"PAM missing-value policy changed: {model}")


def probability_paths_by_model(root: Path) -> dict[str, dict[str, Path]]:
    result: dict[str, dict[str, Path]] = {}
    for model, info in threshold_audit_models(root).items():
        directory = Path(info["probability_dir"])
        if not directory.is_absolute():
            directory = root / directory
        paths = sorted(directory.glob("*.tif"))
        keyed = {tile_key(path): path for path in paths}
        if len(keyed) != len(paths):
            raise ValueError(f"Duplicate spatial tile keys for {model}")
        if len(keyed) != 169:
            raise ValueError(f"Expected 169 V2 probability tiles for {model}, found {len(keyed)}")
        if any(require_v2_result(root, path).parent != directory.resolve() for path in paths):
            raise ValueError(f"Probability tiles must resolve inside the V2 directory: {model}")
        result[model] = keyed
    common = set.intersection(*(set(paths) for paths in result.values()))
    if not common:
        raise ValueError("No common probability tiles across models.")
    for model, paths in result.items():
        if set(paths) != common:
            raise ValueError(f"Probability tile coverage differs for {model}.")
    return result


def geodesic_row_pixel_areas(src: rasterio.DatasetReader) -> np.ndarray:
    if src.transform.b != 0 or src.transform.d != 0:
        raise ValueError("Rotated rasters are not supported.")
    transformer = Transformer.from_crs(CRS.from_user_input(src.crs), CRS.from_epsg(4326), always_xy=True)
    geod = CRS.from_epsg(4326).get_geod()
    areas = np.zeros(src.height, dtype="float64")
    for row in range(src.height):
        corners = [
            src.transform * (0, row),
            src.transform * (1, row),
            src.transform * (1, row + 1),
            src.transform * (0, row + 1),
        ]
        lon, lat = transformer.transform([point[0] for point in corners], [point[1] for point in corners])
        area, _ = geod.polygon_area_perimeter(lon, lat)
        areas[row] = abs(area)
    return areas


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator != 0 else float("nan")


def ensure_import_path() -> None:
    root = repo_root()
    src = root / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
