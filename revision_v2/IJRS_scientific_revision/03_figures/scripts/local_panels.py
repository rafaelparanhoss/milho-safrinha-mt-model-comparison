from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import box
from rasterio.features import rasterize
from rasterio.transform import Affine
from rasterio.windows import Window
import yaml
from pyproj import Geod
import rasterio


GEOD = Geod(ellps="WGS84")
TITLE_RGB = "NIR-SWIR1-RED"
def stretch_rgb(rgb: np.ndarray, limits: list[tuple[float, float]]) -> np.ndarray:
    output = np.zeros((rgb.shape[1], rgb.shape[2], 3), dtype="float32")
    for idx, (lo, hi) in enumerate(limits):
        output[..., idx] = np.clip((rgb[idx].astype("float32") - lo) / (hi - lo), 0, 1)
    output[np.all(rgb == 0, axis=0)] = 0
    return output


def reference_patch(
    reference: gpd.GeoDataFrame,
    bounds: tuple[float, float, float, float],
    shape: tuple[int, int],
    transform: Affine,
    class_field: str,
) -> tuple[np.ndarray, gpd.GeoDataFrame, int]:
    subset = reference[reference.intersects(box(*bounds))].copy()
    result = np.full(shape, 255, dtype="uint8")
    if subset.empty:
        return result, subset, 0
    class0 = subset[subset[class_field] == 0]
    class1 = subset[subset[class_field] == 1]
    mask0 = rasterize(
        [(geom, 1) for geom in class0.geometry if geom is not None and not geom.is_empty],
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    mask1 = rasterize(
        [(geom, 1) for geom in class1.geometry if geom is not None and not geom.is_empty],
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    result[mask0 == 1] = 0
    result[mask1 == 1] = 1
    conflicts = (mask0 == 1) & (mask1 == 1)
    result[conflicts] = 254
    return result, subset, int(conflicts.sum())


def model_rgb(mask: np.ndarray, palette: dict[str, str]) -> np.ndarray:
    image = np.empty((*mask.shape, 3), dtype="float32")
    image[:] = matplotlib.colors.to_rgb(palette["nodata"])
    image[mask == 0] = matplotlib.colors.to_rgb(palette["non_maize"])
    image[mask == 1] = matplotlib.colors.to_rgb(palette["maize"])
    image[mask == 254] = matplotlib.colors.to_rgb(palette["conflict"])
    return image


def reference_rgb(mask: np.ndarray, palette: dict[str, str]) -> np.ndarray:
    image = np.empty((*mask.shape, 3), dtype="float32")
    image[:] = matplotlib.colors.to_rgb(palette["no_sample"])
    image[mask == 0] = matplotlib.colors.to_rgb(palette["non_maize"])
    image[mask == 1] = matplotlib.colors.to_rgb(palette["maize"])
    image[mask == 254] = matplotlib.colors.to_rgb(palette["conflict"])
    return image


def add_scale_bar(
    ax: plt.Axes,
    bounds: tuple[float, float, float, float],
    distance_km: float,
) -> None:
    minx, miny, maxx, maxy = bounds
    latitude = (miny + maxy) / 2
    _, _, width_m = GEOD.inv(minx, latitude, maxx, latitude)
    fraction = min(0.48, distance_km * 1000 / max(width_m, 1))
    x0, y0 = 0.07, 0.07
    ax.plot(
        [x0, x0 + fraction],
        [y0, y0],
        transform=ax.transAxes,
        color="white",
        linewidth=4,
        solid_capstyle="butt",
    )
    ax.plot(
        [x0, x0 + fraction],
        [y0, y0],
        transform=ax.transAxes,
        color="black",
        linewidth=1.5,
        solid_capstyle="butt",
    )
    ax.text(
        x0 + fraction / 2,
        y0 + 0.025,
        f"{distance_km:g} km",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=7,
        color="white",
        bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.55, "pad": 1.2},
    )


def save_figure(fig: plt.Figure, path: Path, dpi: int) -> None:
    kwargs: dict[str, Any] = {
        "dpi": dpi,
        "facecolor": "white",
        "bbox_inches": "tight",
        "pad_inches": 0.03,
    }
    if path.suffix.lower() in {".tif", ".tiff"}:
        kwargs["pil_kwargs"] = {"compression": "tiff_lzw"}
    fig.savefig(path, **kwargs)


def plot_panel(
    path: Path,
    rgb: np.ndarray,
    reference: np.ndarray,
    model_arrays: dict[str, np.ndarray],
    models: list[dict[str, str]],
    bounds: tuple[float, float, float, float],
    limits: list[tuple[float, float]],
    model_palette: dict[str, str],
    reference_palette: dict[str, str],
    scale_bar_km: float,
    dpi: int,
) -> str:
    include_reference = bool(np.isin(reference, [0, 1]).any())
    if include_reference:
        layout = [
            ("rgb", TITLE_RGB),
            ("reference", "Reference data"),
            ("unet2d", "U-Net 2D"),
            ("deeplabv3plus", "DeepLabV3+"),
            ("fcn_vgg", "FCN/VGG"),
            ("unetpp", "U-Net++"),
            ("xgboost", "XGBoost"),
            ("random_forest", "Random Forest"),
            ("hrnet_lite", "HRNet Lite"),
        ]
        rows, cols = 3, 3
        layout_name = "3x3_with_reference"
    else:
        layout = [
            ("rgb", TITLE_RGB),
            ("unet2d", "U-Net 2D"),
            ("deeplabv3plus", "DeepLabV3+"),
            ("fcn_vgg", "FCN/VGG"),
            ("unetpp", "U-Net++"),
            ("xgboost", "XGBoost"),
            ("random_forest", "Random Forest"),
            ("hrnet_lite", "HRNet Lite"),
        ]
        rows, cols = 2, 4
        layout_name = "2x4_without_reference"

    title_lookup = {model["key"]: model["title"] for model in models}
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(cols * 2.55, rows * 2.55),
        facecolor="white",
        squeeze=False,
    )
    for ax, (key, title) in zip(axes.flat, layout):
        if key == "rgb":
            ax.imshow(stretch_rgb(rgb, limits), interpolation="nearest")
            add_scale_bar(ax, bounds, scale_bar_km)
        elif key == "reference":
            ax.imshow(reference_rgb(reference, reference_palette), interpolation="nearest")
        else:
            ax.imshow(model_rgb(model_arrays[key], model_palette), interpolation="nearest")
            title = title_lookup[key]
        ax.set_title(title, fontsize=10, pad=5)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.subplots_adjust(
        left=0.012,
        right=0.988,
        bottom=0.012,
        top=0.965,
        wspace=0.035,
        hspace=0.12,
    )
    save_figure(fig, path, dpi)
    plt.close(fig)
    return layout_name



def main():
    out = Path(__file__).resolve().parents[1]
    root = out.parents[2]
    inputs = root / 'data/figure_inputs'
    cfg = yaml.safe_load((root / 'configs/local_panels.yaml').read_text(encoding='utf8'))
    v = root / 'revision_v2'
    refs = gpd.read_file(v / 'data_processed/samples_final_split_revision_v2_500m.gpkg').to_crs(4326)
    outputs = json.loads((v / 'audit/v2_statewide_area_verification.json').read_text())['models']
    for c in pd.read_csv(inputs / 'candidate_cases.csv').itertuples():
        if not str(c.case_id).replace('_', '').replace('-', '').isalnum():
            raise ValueError("Expected a case identifier, not a path")
        window = Window(c.x, c.y, c.width, c.height)
        with rasterio.open(inputs / 'canonical_input.vrt') as cube:
            rgb = cube.read([4, 5, 3], window=window)
            transform = cube.window_transform(window)
            bounds = cube.window_bounds(window)
        ref, _, _ = reference_patch(refs, bounds, (c.height, c.width), transform, 'class')
        arrays = {}
        for model in outputs:
            with rasterio.open(model['state_map']) as src:
                if src.window_transform(window) != transform:
                    raise ValueError("Input and prediction grids differ")
                arrays[model['slug']] = src.read(1, window=window)
        plot_panel(out / f'{c.case_id}_individual.png', rgb, ref, arrays, cfg['models'],
                   bounds, cfg['rgb_display_limits'], cfg['model_palette'],
                   cfg['reference_palette_main'], 5, 600)


if __name__ == '__main__':
    main()
