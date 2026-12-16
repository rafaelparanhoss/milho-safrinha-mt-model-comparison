from __future__ import annotations

from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling

from src.models.catalog import MODEL_SLUG, state_maps
from src.utils.files import FIGURES, OUTPUTS, ROOT


MODEL_ORDER = [
    "U-Net 2D",
    "DeepLabV3+",
    "FCN/VGG",
    "U-Net++",
    "XGBoost",
    "Random Forest",
    "HRNet Lite",
]
LIMIT_HA = 100_000.0
MISSING_COLOR = "#B8B8B8"
EDGE_COLOR = "white"

FIGSIZE = (13.2, 7.35)

DPI = 400


def configure_typography() -> None:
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
            "axes.labelweight": "normal",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def configure_map_axis(
    ax: plt.Axes,
    bounds: tuple[float, float, float, float],
    title: str,
    fontsize: float,
) -> None:
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.margins(0)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_title(title, fontsize=fontsize, fontweight="semibold", pad=2)
    ax.set_axis_off()


def add_clean_colorbar(ax: plt.Axes, norm: TwoSlopeNorm) -> None:
    ax.set_axis_off()
    cax = ax.inset_axes([0.42, 0.16, 0.16, 0.73])
    scalar = ScalarMappable(norm=norm, cmap="RdBu_r")
    colorbar = plt.colorbar(scalar, cax=cax, orientation="vertical", extend="both")
    colorbar.set_ticks([-100_000, -50_000, 0, 50_000, 100_000])
    colorbar.set_ticklabels(["-100,000", "-50,000", "0", "+50,000", "+100,000"])
    colorbar.ax.tick_params(labelsize=11.5, length=2.5, pad=2)
    colorbar_label = "Difference between mapped area\nand PAM/IBGE (ha)"
    colorbar.set_label(
        colorbar_label,
        fontsize=12.2,
        labelpad=7,
    )
    colorbar.ax.yaxis.set_label_position("left")


def render_municipal(
    output_paths: list[Path],
    municipalities: gpd.GeoDataFrame,
    fixed: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=FIGSIZE, facecolor="white", squeeze=False)
    flat = axes.ravel()
    bounds = tuple(float(value) for value in municipalities.total_bounds)
    norm = TwoSlopeNorm(vmin=-LIMIT_HA, vcenter=0, vmax=LIMIT_HA)

    for index, model in enumerate(MODEL_ORDER):
        ax = flat[index]
        values = fixed[fixed["model"].eq(model)].set_index("municipality_key")["difference_ha"]
        layer = municipalities.copy()
        layer["difference_ha"] = layer["municipality_key"].map(values)
        layer.plot(
            ax=ax,
            column="difference_ha",
            cmap="RdBu_r",
            norm=norm,
            edgecolor=EDGE_COLOR,
            linewidth=0.18,
            missing_kwds={
                "color": MISSING_COLOR,
                "edgecolor": EDGE_COLOR,
                "linewidth": 0.18,
            },
        )
        configure_map_axis(ax, bounds, model, fontsize=14)

    add_clean_colorbar(flat[7], norm)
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
                "Title": "Municipal differences between mapped area and PAM/IBGE",
                "Creator": "Matplotlib",
            },
        )
    plt.close(fig)


MAIZE_COLOR = "#4C956C"
NON_MAIZE_COLOR = "#F0F0F0"
NODATA_COLOR = "#FFFFFF"
BOUNDARY_COLOR = "#555555"
MAX_RASTER_SIZE = 1600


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


def render_state(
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
        configure_map_axis(ax, bounds, model, fontsize=12)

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


def paths(number):
    return [FIGURES / f"Figure_{str(number).zfill(2)}.{ext}" for ext in ("png", "pdf")]


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    maps = state_maps()
    configure_typography()
    geometry = gpd.read_file(ROOT / 'data/vector/MT_Join_2023.shp').to_crs(4674).reset_index(drop=True)
    geometry['municipality_key'] = geometry.NM_MUN.astype(str).str.strip()
    municipal_path = OUTPUTS / 'results/municipal_area/municipal_area_comparison.csv'
    fixed = pd.read_csv(municipal_path)
    assert len(fixed) == 987 and fixed.threshold.eq(.5).all()
    render_municipal(paths(5), geometry, fixed)
    print('Figure 5 complete', flush=True)
    arrays, metas = {}, {}
    for model in MODEL_ORDER:
        arrays[model], metas[model] = read_raster(maps[MODEL_SLUG[model]])
    validate_grids(metas)
    render_state(paths('S2'), arrays, metas, gpd.read_file(ROOT / 'data/vector/limits/mt_boundary.gpkg'))
    print('Figure S2 complete', flush=True)

if __name__ == '__main__':
    main()
