from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import geopandas as gpd
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib import font_manager
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.warp import reproject
from shapely.geometry import box

SLUG = {'U-Net 2D':'unet2d', 'U-Net++':'unetpp','DeepLabV3+':'deeplabv3plus',
        'FCN/VGG':'fcn_vgg','HRNet Lite':'hrnet_lite','Random Forest':'random_forest','XGBoost':'xgboost'}





AOI_TABLE = Path("data/figure_inputs/aoi_candidates_ranked.csv")
OUTPUT_STEM = "Figure_04"
THRESHOLD = 0.50
PANEL_SIZE = 420
CONTEXT_EXPANSION = 1.75


@dataclass(frozen=True)
class FigureRow:
    model: str
    aoi_id: str
    selection_note: str


ROWS = [
    FigureRow("U-Net 2D", "clear_maize_agreement_01", "High agreement area with continuous U-Net 2D response."),
    FigureRow("U-Net++", "clear_maize_agreement_05", "High agreement area with many local reference polygons."),
    FigureRow("DeepLabV3+", "deeplabv3plus_excess_02", "Area where DeepLabV3+ tends to map a larger extent."),
    FigureRow("FCN/VGG", "tabular_vs_segmentation_detail_02", "Agricultural area with visible model disagreement."),
    FigureRow("HRNet Lite", "hrnet_lite_conservative_06", "Area where HRNet Lite is comparatively conservative, with local reference support."),
    FigureRow("Random Forest", "tabular_vs_segmentation_detail_01", "Area highlighting pixel-level/tabular fragmentation."),
    FigureRow("XGBoost", "tabular_vs_segmentation_detail_05", "Tabular-model comparison area with dense reference support."),
]


def parse_bbox(value: str) -> tuple[float, float, float, float]:
    parts = [float(v.strip()) for v in value.split(",")]
    if len(parts) != 4:
        raise ValueError(f"Invalid bbox: {value}")
    return parts[0], parts[1], parts[2], parts[3]


def expand_bbox(bbox: tuple[float, float, float, float], factor: float) -> tuple[float, float, float, float]:
    minx, miny, maxx, maxy = bbox
    cx = (minx + maxx) / 2.0
    cy = (miny + maxy) / 2.0
    half_w = (maxx - minx) * factor / 2.0
    half_h = (maxy - miny) * factor / 2.0
    return cx - half_w, cy - half_h, cx + half_w, cy + half_h


def bbox_intersection_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    minx = max(a[0], b[0])
    miny = max(a[1], b[1])
    maxx = min(a[2], b[2])
    maxy = min(a[3], b[3])
    if maxx <= minx or maxy <= miny:
        return 0.0
    return (maxx - minx) * (maxy - miny)


def read_raster_window(
    path: Path,
    bbox: tuple[float, float, float, float],
    indexes: list[int] | int,
    out_size: int,
    resampling: Resampling,
    fill_value: float,
) -> np.ndarray:
    with rasterio.open(path) as src:
        window = window_from_bounds(*bbox, transform=src.transform).round_offsets().round_lengths()
        if isinstance(indexes, list):
            out_shape = (len(indexes), out_size, out_size)
        else:
            out_shape = (out_size, out_size)
        arr = src.read(
            indexes,
            window=window,
            out_shape=out_shape,
            boundless=True,
            fill_value=fill_value,
            resampling=resampling,
        )
    return arr.astype("float32", copy=False)


def stretch_rgb(rgb: np.ndarray) -> np.ndarray:
    arr = np.moveaxis(rgb, 0, -1).astype("float32", copy=False)
    out = np.zeros_like(arr, dtype="float32")
    for i in range(3):
        band = arr[:, :, i]
        valid = np.isfinite(band) & (band > 0)
        if valid.any():
            lo, hi = np.nanpercentile(band[valid], [2, 98])
            if math.isclose(float(lo), float(hi)):
                hi = lo + 1.0
            out[:, :, i] = np.clip((band - lo) / (hi - lo), 0, 1)
    return out


def draw_context_rectangle(
    ax: plt.Axes,
    context_bbox: tuple[float, float, float, float],
    patch_bbox: tuple[float, float, float, float],
) -> None:
    xmin, ymin, xmax, ymax = context_bbox
    pxmin, pymin, pxmax, pymax = patch_bbox
    x0 = (pxmin - xmin) / (xmax - xmin) * PANEL_SIZE
    x1 = (pxmax - xmin) / (xmax - xmin) * PANEL_SIZE
    y0 = PANEL_SIZE - (pymax - ymin) / (ymax - ymin) * PANEL_SIZE
    y1 = PANEL_SIZE - (pymin - ymin) / (ymax - ymin) * PANEL_SIZE
    ax.add_patch(
        mpl.patches.Rectangle(
            (x0, y0),
            x1 - x0,
            y1 - y0,
            fill=False,
            edgecolor="#cc1f1a",
            linewidth=1.7,
        )
    )


def probability_tiles(probability_dir: Path, bbox: tuple[float, float, float, float]) -> list[Path]:
    candidates: list[tuple[float, Path]] = []
    for path in sorted(probability_dir.glob("*.tif")):
        with rasterio.open(path) as src:
            tile_bbox = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
        area = bbox_intersection_area(tile_bbox, bbox)
        if area > 0:
            candidates.append((area, path))
    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        raise FileNotFoundError(f"No probability tiles intersect {bbox} in {probability_dir}")
    return [path for _, path in candidates]


def read_probability_panel(probability_dir: Path, bbox: tuple[float, float, float, float]) -> tuple[np.ndarray, list[Path]]:
    paths = probability_tiles(probability_dir, bbox)
    dst = np.full((PANEL_SIZE, PANEL_SIZE), np.nan, dtype="float32")
    dst_transform = from_bounds(*bbox, width=PANEL_SIZE, height=PANEL_SIZE)

    for path in paths:
        with rasterio.open(path) as src:
            src_bbox = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
            overlap = (
                max(src_bbox[0], bbox[0]),
                max(src_bbox[1], bbox[1]),
                min(src_bbox[2], bbox[2]),
                min(src_bbox[3], bbox[3]),
            )
            if overlap[2] <= overlap[0] or overlap[3] <= overlap[1]:
                continue
            window = window_from_bounds(*overlap, transform=src.transform).round_offsets().round_lengths()
            src_data = src.read(1, window=window).astype("float32", copy=False)
            if src.nodata is not None:
                src_data = np.where(src_data == src.nodata, np.nan, src_data)
            temp = np.full_like(dst, np.nan)
            reproject(
                source=src_data,
                destination=temp,
                src_transform=src.window_transform(window),
                src_crs=src.crs,
                dst_transform=dst_transform,
                dst_crs=src.crs,
                src_nodata=np.nan,
                dst_nodata=np.nan,
                resampling=Resampling.bilinear,
            )
            dst = np.where(np.isfinite(temp), temp, dst)
    return np.clip(dst, 0, 1), paths


def read_binary_panel(path: Path, bbox: tuple[float, float, float, float]) -> np.ndarray:
    arr = read_raster_window(path, bbox, 1, PANEL_SIZE, Resampling.nearest, fill_value=255)
    return np.where(arr == 1, 1, 0).astype("uint8")


def rasterize_reference(
    samples: gpd.GeoDataFrame,
    bbox: tuple[float, float, float, float],
) -> tuple[np.ndarray, dict[int, int]]:
    subset = samples[samples.intersects(box(*bbox))].copy()
    transform = from_bounds(*bbox, width=PANEL_SIZE, height=PANEL_SIZE)
    out = np.zeros((PANEL_SIZE, PANEL_SIZE), dtype="uint8")
    counts = {0: 0, 1: 0}
    if subset.empty:
        return out, counts
    shapes = []
    for _, row in subset.iterrows():
        cls = int(row["class"])
        if cls in counts:
            counts[cls] += 1
        value = 2 if cls == 1 else 1
        shapes.append((row.geometry, value))
    out = rasterize(
        shapes,
        out_shape=(PANEL_SIZE, PANEL_SIZE),
        transform=transform,
        fill=0,
        dtype="uint8",
        all_touched=False,
    )
    return out, counts


def load_aoi_records(root: Path) -> dict[str, dict[str, object]]:
    table = pd.read_csv(root / AOI_TABLE)
    records = {}
    for row in ROWS:
        match = table.loc[table["candidate_id"] == row.aoi_id]
        if match.empty:
            raise ValueError(f"AOI not found: {row.aoi_id}")
        record = match.iloc[0].to_dict()
        record["bbox"] = parse_bbox(str(record["bbox_epsg4326"]))
        records[row.aoi_id] = record
    return records


def style_axes(ax: plt.Axes) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.30)
        spine.set_color("#bdbdbd")


def main() -> int:
    out_dir = Path(__file__).resolve().parents[1]
    root = out_dir.parents[2]
    times_path = Path(font_manager.findfont("Times New Roman", fallback_to_default=False))
    if not times_path.exists():
        raise FileNotFoundError(f"Times New Roman regular font was not found: {times_path}")
    font_manager.fontManager.addfont(times_path)
    mpl.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 9,
            "font.weight": "normal",
            "axes.titlesize": 10,
            "axes.titleweight": "normal",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    rgb_path = root / "data/figure_inputs/rgb_composite_mt.tif"
    samples_path = root / "revision_v2/data_processed/samples_final_split_revision_v2_500m.gpkg"
    samples = gpd.read_file(samples_path).to_crs("EPSG:4326")
    aoi_records = load_aoi_records(root)

    columns = ["Context", "Input patch", "Local reference", "Probability", "Binary prediction"]
    fig, axes = plt.subplots(len(ROWS), len(columns), figsize=(9.7, 12.65), constrained_layout=False)
    fig.patch.set_facecolor("white")

    ref_cmap = ListedColormap(["#ffffff", "#d0d0d0", "#111111"])
    binary_cmap = ListedColormap(["#ffffff", "#111111"])
    probability_image = None
    patch_index = []

    for r, row in enumerate(ROWS):
        aoi = aoi_records[row.aoi_id]
        bbox = aoi["bbox"]
        context_bbox = expand_bbox(bbox, CONTEXT_EXPANSION)
        run_dir = root / "revision_v2/experiment_v2/inference" / SLUG[row.model]
        probability_dir = run_dir / "probability"
        binary_path = run_dir / "mosaics/mt_clipped/attempt_001_milho_thr_0p50_mt.tif"

        context_rgb = stretch_rgb(read_raster_window(rgb_path, context_bbox, [1, 2, 3], PANEL_SIZE, Resampling.bilinear, 0))
        patch_rgb = stretch_rgb(read_raster_window(rgb_path, bbox, [1, 2, 3], PANEL_SIZE, Resampling.bilinear, 0))
        reference, reference_counts = rasterize_reference(samples, bbox)
        probability, prob_paths = read_probability_panel(probability_dir, bbox)
        binary = read_binary_panel(binary_path, bbox)

        axes[r, 0].imshow(context_rgb)
        draw_context_rectangle(axes[r, 0], context_bbox, bbox)
        axes[r, 1].imshow(patch_rgb)
        axes[r, 2].imshow(reference, vmin=0, vmax=2, cmap=ref_cmap, interpolation="nearest")
        probability_image = axes[r, 3].imshow(probability, vmin=0, vmax=1, cmap="viridis")
        axes[r, 4].imshow(binary, vmin=0, vmax=1, cmap=binary_cmap, interpolation="nearest")

        axes[r, 0].text(
            -0.075,
            0.5,
            row.model,
            transform=axes[r, 0].transAxes,
            rotation=90,
            va="center",
            ha="right",
            fontsize=10,
            fontweight="normal",
        )
        for c in range(len(columns)):
            style_axes(axes[r, c])

        patch_index.append(
            {
                "model": row.model,
                "context_source": str(rgb_path.relative_to(root)),
                "patch_source": str(rgb_path.relative_to(root)),
                "probability_source": "; ".join(str(p.relative_to(root)) for p in prob_paths),
                "binary_source": str(binary_path.relative_to(root)),
                "ground_truth_source": str(samples_path.relative_to(root)),
                "patch_id": row.aoi_id,
                "tile_id": str(aoi.get("tile_id_or_source", "")),
                "bbox_minx": bbox[0],
                "bbox_miny": bbox[1],
                "bbox_maxx": bbox[2],
                "bbox_maxy": bbox[3],
                "reference_maize_polygons": reference_counts[1],
                "reference_non_maize_polygons": reference_counts[0],
                "notes": row.selection_note,
            }
        )

    for c, title in enumerate(columns):
        axes[0, c].set_title(title, pad=5, fontweight="normal")

    fig.subplots_adjust(left=0.085, right=0.90, top=0.975, bottom=0.018, wspace=0.035, hspace=0.030)
    if probability_image is not None:
        cbar_ax = fig.add_axes([0.925, 0.18, 0.013, 0.64])
        cbar = fig.colorbar(probability_image, cax=cbar_ax)
        cbar.set_label("Probability", fontsize=10)
        cbar.ax.tick_params(labelsize=9)

    png = out_dir / f"{OUTPUT_STEM}.png"
    pdf = out_dir / f"{OUTPUT_STEM}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    index_path = out_dir / f"{OUTPUT_STEM}_patch_index.csv"
    pd.DataFrame(patch_index).to_csv(index_path, index=False, encoding="utf-8")

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
