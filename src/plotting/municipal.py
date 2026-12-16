from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.cm import ScalarMappable
from matplotlib.colors import TwoSlopeNorm
import pandas as pd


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
DPI_DEFAULT = 400
FONT_SIZE_INCREASE = 0.0


def scaled_font_size(base_size: float) -> float:
    return base_size + FONT_SIZE_INCREASE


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
) -> None:
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.margins(0)
    ax.set_aspect("equal", adjustable="box", anchor="C")
    ax.set_title(title, fontsize=scaled_font_size(10.0), fontweight="semibold", pad=2)
    ax.set_axis_off()


def target_municipalities(municipalities: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    names = municipalities["municipality_key"].str.casefold()
    target = municipalities[
        names.eq("paranatinga")
        | names.str.startswith("nova ubirat")
        | names.eq("sorriso")
    ].copy()
    if len(target) != 3:
        raise ValueError(
            "Could not uniquely locate Paranatinga, Nova Ubirata, and Sorriso "
            f"(matches={target['municipality_key'].tolist()})"
        )
    target["marker"] = ""
    target.loc[target["municipality_key"].str.casefold().eq("paranatinga"), "marker"] = "1"
    target.loc[target["municipality_key"].str.casefold().str.startswith("nova ubirat"), "marker"] = "2"
    target.loc[target["municipality_key"].str.casefold().eq("sorriso"), "marker"] = "3"
    return target


def add_target_markers(ax: plt.Axes, target: gpd.GeoDataFrame) -> None:
    target.boundary.plot(ax=ax, color="#4A4A4A", linewidth=0.34, zorder=4)
    points = target.geometry.representative_point()
    for marker, point in zip(target["marker"], points):
        ax.text(
            point.x,
            point.y,
            marker,
            ha="center",
            va="center",
            fontsize=scaled_font_size(5.5),
            color="#111111",
            zorder=5,
            bbox={
                "boxstyle": "circle,pad=0.13",
                "facecolor": "white",
                "edgecolor": "#4A4A4A",
                "linewidth": 0.35,
                "alpha": 0.92,
            },
        )


def add_clean_colorbar(ax: plt.Axes, norm: TwoSlopeNorm, labeled: bool) -> None:
    ax.set_axis_off()
    large_labeled_layout = labeled and FONT_SIZE_INCREASE >= 4.0
    if large_labeled_layout:
        cax = ax.inset_axes([0.25, 0.18, 0.15, 0.68])
    else:
        bottom = 0.32 if labeled else 0.16
        height = 0.58 if labeled else 0.73
        cax = ax.inset_axes([0.42, bottom, 0.16, height])
    scalar = ScalarMappable(norm=norm, cmap="RdBu_r")
    colorbar = plt.colorbar(scalar, cax=cax, orientation="vertical", extend="both")
    colorbar.set_ticks([-100_000, -50_000, 0, 50_000, 100_000])
    colorbar.set_ticklabels(["-100,000", "-50,000", "0", "+50,000", "+100,000"])
    colorbar.ax.tick_params(labelsize=scaled_font_size(7.5), length=2.5, pad=2)
    colorbar_label = (
        "Difference between mapped area\nand PAM/IBGE (ha)"
        if FONT_SIZE_INCREASE >= 4.0
        else "Difference between mapped area and PAM/IBGE (ha)"
    )
    colorbar.set_label(
        colorbar_label,
        fontsize=scaled_font_size(8.2),
        labelpad=7,
    )
    colorbar.ax.yaxis.set_label_position("left")
    if labeled:
        if large_labeled_layout:
            ax.text(
                0.64,
                0.34,
                "1  Paranatinga\n2  Nova Ubirat\u00e3\n3  Sorriso",
                ha="left",
                va="center",
                fontsize=scaled_font_size(6.8),
                linespacing=1.45,
                color="#222222",
            )
        else:
            ax.text(
                0.50,
                0.095,
                "1  Paranatinga     2  Nova Ubirat\u00e3     3  Sorriso",
                ha="center",
                va="center",
                fontsize=scaled_font_size(6.8),
                color="#222222",
            )


def render_figure(
    output_paths: list[Path],
    municipalities: gpd.GeoDataFrame,
    fixed: pd.DataFrame,
    dpi: int,
    labeled: bool,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=FIGSIZE, facecolor="white", squeeze=False)
    flat = axes.ravel()
    bounds = tuple(float(value) for value in municipalities.total_bounds)
    norm = TwoSlopeNorm(vmin=-LIMIT_HA, vcenter=0, vmax=LIMIT_HA)
    targets = target_municipalities(municipalities) if labeled else None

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
        if targets is not None:
            add_target_markers(ax, targets)
        configure_map_axis(ax, bounds, model)

    add_clean_colorbar(flat[7], norm, labeled)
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
            dpi=dpi,
            bbox_inches="tight",
            pad_inches=0.02,
            facecolor="white",
            metadata={
                "Title": "Municipal differences between mapped area and PAM/IBGE",
                "Creator": "Matplotlib",
            },
        )
    plt.close(fig)
