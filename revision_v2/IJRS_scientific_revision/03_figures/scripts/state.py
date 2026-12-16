from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Patch
import numpy as np
import rasterio
from rasterio.enums import Resampling


MODEL_ORDER = [
    "U-Net 2D",
    "DeepLabV3+",
    "FCN/VGG",
    "U-Net++",
    "XGBoost",
    "Random Forest",
    "HRNet Lite",
]
MAIZE_COLOR = "#4C956C"
NON_MAIZE_COLOR = "#F0F0F0"
NODATA_COLOR = "#FFFFFF"
BOUNDARY_COLOR = "#555555"

FIGSIZE = (13.2, 7.35)
DPI = 400
MAX_RASTER_SIZE = 1600


def configure_typography() -> str:
    TIMES_PATH = Path(font_manager.findfont("Times New Roman", fallback_to_default=False))
    if not TIMES_PATH.exists():
        raise FileNotFoundError(f"Times New Roman font not found: {TIMES_PATH}")
    font_manager.fontManager.addfont(str(TIMES_PATH))
    family = font_manager.FontProperties(fname=str(TIMES_PATH)).get_name()
    plt.rcParams.update(
        {
            "font.family": family,
            "font.weight": "normal",
            "axes.titleweight": "semibold",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return family


def read_raster(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    with rasterio.open(path) as src:
        scale = min(1.0, MAX_RASTER_SIZE / max(src.width, src.height))
        height = max(1, round(src.height * scale))
        width = max(1, round(src.width * scale))
        data = src.read(1, out_shape=(height, width), resampling=Resampling.nearest)
        metadata = {
            "crs": str(src.crs),
            "bounds": tuple(src.bounds),
            "width": src.width,
            "height": src.height,
            "transform": tuple(src.transform),
            "nodata": src.nodata,
        }
    return data, metadata


def validate_grids(metadata: dict[str, dict[str, Any]]) -> None:
    first = metadata[MODEL_ORDER[0]]
    keys = ["crs", "bounds", "width", "height", "transform"]
    for model in MODEL_ORDER[1:]:
        different = [key for key in keys if metadata[model][key] != first[key]]
        if different:
            raise ValueError(f"Raster grid mismatch for {model}: {different}")


def rgba(data: np.ndarray) -> np.ndarray:
    image = np.empty((*data.shape, 4), dtype="float32")
    image[:] = matplotlib.colors.to_rgba(NODATA_COLOR)
    image[data == 0] = matplotlib.colors.to_rgba(NON_MAIZE_COLOR)
    image[data == 1] = matplotlib.colors.to_rgba(MAIZE_COLOR)
    return image


def configure_map_axis(
    ax: plt.Axes,
    bounds: tuple[float, float, float, float],
    title: str,
) -> None:
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.margins(0)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_title(title, fontsize=12, fontweight="semibold", pad=2)
    ax.set_axis_off()


def add_legend(ax: plt.Axes) -> None:
    ax.set_axis_off()
    handles = [
        Patch(
            facecolor=MAIZE_COLOR,
            edgecolor="#666666",
            linewidth=0.4,
            label="Second-season maize",
        ),
        Patch(
            facecolor=NON_MAIZE_COLOR,
            edgecolor="#999999",
            linewidth=0.4,
            label="Non-maize",
        ),
    ]
    ax.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 0.60),
        frameon=False,
        fontsize=11,
        handlelength=1.5,
        handleheight=1.1,
        labelspacing=0.8,
    )


def build_figure(
    output_paths: list[Path],
    arrays: dict[str, np.ndarray],
    metadata: dict[str, dict[str, Any]],
    boundary: gpd.GeoDataFrame,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=FIGSIZE, facecolor="white", squeeze=False)
    flat = axes.ravel()
    bounds = metadata[MODEL_ORDER[0]]["bounds"]
    boundary_plot = boundary.to_crs(metadata[MODEL_ORDER[0]]["crs"])

    for index, model in enumerate(MODEL_ORDER):
        ax = flat[index]
        ax.imshow(
            rgba(arrays[model]),
            extent=(bounds[0], bounds[2], bounds[1], bounds[3]),
            origin="upper",
            interpolation="nearest",
        )
        boundary_plot.boundary.plot(
            ax=ax,
            color=BOUNDARY_COLOR,
            linewidth=0.42,
            zorder=3,
        )
        configure_map_axis(ax, bounds, model)

    add_legend(flat[7])
    fig.subplots_adjust(
        left=0.006,
        right=0.994,
        bottom=0.014,
        top=0.982,
        wspace=0.03,
        hspace=0.12,
    )
    for output_path in output_paths:
        fig.savefig(
            output_path,
            dpi=DPI,
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor="white",
            metadata={
                "Title": "Statewide binary second-season maize maps by model",
                "Creator": "Matplotlib",
            },
        )
    plt.close(fig)
