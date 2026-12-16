"""Use final V2 tables, display grids and original local-figure helpers only."""
from pathlib import Path
import os,sys,json,importlib.util
for k in ('GDAL_DATA','PROJ_LIB','PROJ_DATA'):os.environ.pop(k,None)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
import numpy as np,pandas as pd,geopandas as gp,rasterio as rio
from rasterio.windows import Window
from rasterio.plot import plotting_extent
D=Path(__file__).resolve().parents[2];V=D.parent;R=V.parent;E=V/'scientific_enrichment/outputs';T=E/'tables';A=E/'rasters';F=D/'03_figures';S=D/'04_supplementary'
plt.rcParams.update({'font.family':'Times New Roman','font.size':9,'axes.titleweight':'normal','pdf.fonttype':42})
def read(n):return pd.read_csv(T/(n+'.csv'))
def save(fig,p):
 for ext in ('pdf','png'):fig.savefig(p.with_suffix('.'+ext),dpi=600,facecolor='white',bbox_inches='tight',pad_inches=.06)
 plt.close(fig)
def main():
 geo=gp.read_file(R/'data/v3/vector/MT_Join_2023.shp').merge(read('unet_hrnet_location'),left_on='NM_MUN',right_on='municipality',validate='1:1').to_crs(5880)
 fig,axes=plt.subplots(1,2,figsize=(7.1,4),layout='constrained')
 for ax,k,title,cmap,mn in zip(axes,['disagree','net_unet_minus_hrnet'],['(a) Gross spatial disagreement','(b) Net area: U-Net 2D minus HRNet Lite'],['YlGnBu','RdBu_r'],[0,-26]):
  norm=Normalize(mn,26);geo.assign(value=geo[k]/1000).plot(column='value',ax=ax,cmap=cmap,norm=norm,lw=.17,edgecolor='#777')
  ax.set_axis_off();ax.set_title(title);fig.colorbar(plt.cm.ScalarMappable(norm=norm,cmap=cmap),ax=ax,orientation='horizontal',shrink=.85,label='Thousand hectares per municipality')
 save(fig,F/'Figure_06_location')

if __name__ == '__main__':
 main()
