from pathlib import Path
import sys,os,json,hashlib,re
os.environ.setdefault("MPLBACKEND","Agg")
for key in ("GDAL_DATA","PROJ_LIB","PROJ_DATA"):
    os.environ.pop(key,None)  # Use each Python wheel's matching GDAL/PROJ database.
import numpy as np,pandas as pd,rasterio as rio,geopandas as gp
from rasterio.windows import Window
from shapely.geometry import box
E=Path(__file__).resolve().parents[1]; R=E.parents[1]; V=E.parent
O=E/'outputs'; T=O/'tables'; F=O/'figures'; G=O/'vectors'; A=O/'rasters'; C=E/'00_inventory/checkpoints'
sys.path.insert(0,str(V/'src/municipal_area_v2'))
from common import geodesic_row_pixel_areas
def verified_maps():
    audit = json.loads((V/'audit/v2_statewide_area_verification.json').read_text(encoding='utf8'))
    models = audit['models']
    if audit['status'] != 'PASS' or [m['slug'] for m in models] != [
        'unet2d','unetpp','deeplabv3plus','fcn_vgg','hrnet_lite','random_forest','xgboost'
    ]:
        raise ValueError('Expected the seven verified maps in bit order')
    for d in (T,F,A,C):
        d.mkdir(exist_ok=True,parents=True)
    return models, [m['model'] for m in models], [Path(m['state_map']) for m in models]
munfile=R/'data/v3/vector/MT_Join_2023.shp'
ref=V/'data_processed/samples_final_split_revision_v2_500m.gpkg'; ext=V/'data_processed/external_validation_mt_2023_candidate.gpkg'
raw=R/'data/v3/raw/input25_subst_apr01may15'
bits=np.arange(256,dtype='uint8'); NN=np.array([(i&31).bit_count() for i in range(256)],np.uint8); PP=np.array([(i>>5).bit_count() for i in range(256)],np.uint8); votes=NN+PP
def save(df,name):df.to_csv(T/(name+'.csv'),index=False,encoding='utf-8-sig')
def md(path,s):(E/path).write_text(s.strip()+'\n',encoding='utf8')
def tif(name):return A/(name+'.tif')
def cubeindex():
 out={}
 for f in sorted(raw.glob('*.tif')):
  mt=re.search(r'x(-?\d+)p00_y(-?\d+)p00',f.name); assert mt
  out[tuple(map(int,mt.groups()))]=f
 assert len(out)==169
 return out
def grid_offset(src,other):
 assert src.crs==other.crs and np.allclose([src.transform.a,src.transform.e],[other.transform.a,other.transform.e],rtol=0,atol=1e-12)
 x,y=(~src.transform)*(other.transform.c,other.transform.f)
 assert max(abs(x-round(x)),abs(y-round(y)))<1e-5,(x,y)
 return round(x),round(y)
