from pathlib import Path
from typing import Any
import re
import numpy as np
import rasterio
from pyproj import CRS, Transformer

COORD_RE = re.compile(r"(x[-+]?\d+(?:[p.]\d+)?_y[-+]?\d+(?:[p.]\d+)?)", re.I)


def tile_id(path: Path) -> str:
    matches = COORD_RE.findall(path.stem)
    return matches[-1].lower() if matches else path.stem


def output_profile(src: rasterio.DatasetReader, dtype: str, nodata: float | int) -> dict[str, Any]:
    return {
        "driver": "GTiff", "height": src.height, "width": src.width, "count": 1,
        "dtype": dtype, "crs": src.crs, "transform": src.transform, "nodata": nodata,
        "tiled": True, "blockxsize": 512, "blockysize": 512, "compress": "deflate",
        "BIGTIFF": "IF_SAFER",
    }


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
