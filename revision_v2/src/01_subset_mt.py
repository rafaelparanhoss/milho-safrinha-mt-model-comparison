from pathlib import Path
import geopandas as gpd
import pandas as pd

REVISION_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = REVISION_DIR.parent
INPUT_STEM = "sample_points_2nd_crop_corn_2023"
INPUT_SHP = REVISION_DIR / f"{INPUT_STEM}.shp"
MT_BOUNDARY = PROJECT_ROOT / "data" / "v3" / "vector" / "limits" / "mt_boundary.gpkg"
PROCESSED_DIR = REVISION_DIR / "data_processed"
OUTPUT_GPKG = PROCESSED_DIR / "external_validation_mt_2023_candidate.gpkg"
OUTPUT_LAYER = "external_validation_mt_2023_candidate"


def spatial_subset(points: gpd.GeoDataFrame, boundary: gpd.GeoDataFrame) -> pd.Series:
    boundary_for_points = boundary.to_crs(points.crs)
    union = boundary_for_points.geometry.union_all()
    return points.geometry.within(union) | points.geometry.touches(union)


if __name__ == "__main__":
    points = gpd.read_file(INPUT_SHP)
    boundary = gpd.read_file(MT_BOUNDARY)
    candidate = points.loc[spatial_subset(points, boundary)].copy()
    if (len(candidate) != 551 or not candidate['2nd_crop'].eq('corn').all()
            or not candidate['year'].astype(int).eq(2023).all() or not candidate.id.is_unique):
        raise ValueError("Unexpected external sample; check source, fields and boundary")
    PROCESSED_DIR.mkdir(exist_ok=True)
    if OUTPUT_GPKG.exists():
        raise FileExistsError(OUTPUT_GPKG)
    candidate.to_file(OUTPUT_GPKG, layer=OUTPUT_LAYER, driver="GPKG")
