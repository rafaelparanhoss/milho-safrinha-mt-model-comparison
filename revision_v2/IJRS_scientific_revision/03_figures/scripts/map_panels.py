"""Reuse publication renderers with verified Revision V2 inputs; never run inference."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import rasterio
import yaml
from rasterio.features import rasterize
from rasterio.enums import Resampling
from rasterio.warp import reproject

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / 'revision_v2/experiment_v2'
OUT = Path(__file__).resolve().parents[1]
REF = ROOT / 'revision_v2/data_processed/samples_final_split_revision_v2_500m.gpkg'
SLUG = {'U-Net 2D':'unet2d', 'U-Net++':'unetpp','DeepLabV3+':'deeplabv3plus',
        'FCN/VGG':'fcn_vgg','HRNet Lite':'hrnet_lite','Random Forest':'random_forest','XGBoost':'xgboost'}


def binary(model):
    slug = SLUG.get(model, model)
    p = V2 / 'inference' / slug / 'mosaics/mt_clipped/attempt_001_milho_thr_0p50_mt.tif'
    assert p.resolve().is_relative_to(V2.resolve()) and p.is_file()
    return p


def paths(number):
    return [OUT / f'Figure_{str(number).zfill(2)}.{ext}' for ext in ('png','pdf')]


def main():
    import municipal as m
    m.FONT_SIZE_INCREASE = 4.0
    m.configure_typography()
    geometry = gpd.read_file(ROOT/'data/v3/vector/MT_Join_2023.shp').to_crs(4674).reset_index(drop=True)
    geometry['municipality_key'] = geometry.NM_MUN.astype(str).str.strip()
    municipal_path = V2/'results/municipal_area/municipal_model_area_long.csv'
    fixed = pd.read_csv(municipal_path)
    assert len(fixed)==987 and fixed.threshold.eq(.5).all()
    m.render_figure(paths(5),geometry,fixed,400,labeled=False)
    print('Figure 5 complete',flush=True)
    import state as m
    arrays, metas = {}, {}
    for model in m.MODEL_ORDER:
        arrays[model], metas[model] = m.read_raster(binary(model))
    m.validate_grids(metas)
    m.configure_typography()
    m.build_figure(paths('S2'),arrays,metas,gpd.read_file(ROOT/'data/v3/vector/limits/mt_boundary.gpkg'))
    print('Figure S2 complete',flush=True)

if __name__ == '__main__':
    main()
