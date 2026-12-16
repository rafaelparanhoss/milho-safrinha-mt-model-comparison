"""Reuse publication renderers with verified benchmark inputs; never run inference."""

import geopandas as gpd
import pandas as pd

from src.utils.files import ROOT, OUTPUTS, FIGURES
from src.utils.maps import state_maps
from src.models.catalog import MODEL_SLUG


def paths(number):
    return [FIGURES / f"Figure_{str(number).zfill(2)}.{ext}" for ext in ("png", "pdf")]


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    maps = state_maps()
    from src.plotting import municipal as m
    m.FONT_SIZE_INCREASE = 4.0
    m.configure_typography()
    geometry = gpd.read_file(ROOT/'data/vector/MT_Join_2023.shp').to_crs(4674).reset_index(drop=True)
    geometry['municipality_key'] = geometry.NM_MUN.astype(str).str.strip()
    municipal_path = OUTPUTS/'results/municipal_area/municipal_model_area_long.csv'
    fixed = pd.read_csv(municipal_path)
    assert len(fixed)==987 and fixed.threshold.eq(.5).all()
    m.render_figure(paths(5),geometry,fixed,400,labeled=False)
    print('Figure 5 complete',flush=True)
    from src.plotting import state as m
    arrays, metas = {}, {}
    for model in m.MODEL_ORDER:
        arrays[model], metas[model] = m.read_raster(maps[MODEL_SLUG[model]])
    m.validate_grids(metas)
    m.configure_typography()
    m.build_figure(paths('S2'),arrays,metas,gpd.read_file(ROOT/'data/vector/limits/mt_boundary.gpkg'))
    print('Figure S2 complete',flush=True)

if __name__ == '__main__':
    main()
