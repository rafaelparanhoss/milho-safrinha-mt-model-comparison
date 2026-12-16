import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import pandas as pd
import geopandas as gp
from src.utils.files import ROOT as R, FIGURES as F
import numpy as np
import rasterio as rio
from rasterio.plot import plotting_extent
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from pyproj import Geod


V = R / 'outputs/spatial'
T = V / 'tables'
A = V / 'rasters'
plt.rcParams.update({'font.family': 'Times New Roman', 'font.size': 9, 'axes.titleweight': 'normal', 'pdf.fonttype': 42})

def read(n):
    return pd.read_csv(T / (n + '.csv'))

def save_location(fig, p):
    for ext in ('pdf', 'png'):
        fig.savefig(p.with_suffix('.' + ext), dpi=600, facecolor='white', bbox_inches='tight', pad_inches=0.06)
    plt.close(fig)

def plot_location():
    F.mkdir(parents=True, exist_ok=True)
    geo = gp.read_file(R / 'data/vector/MT_Join_2023.shp').merge(read('unet_hrnet_location'), left_on='NM_MUN', right_on='municipality', validate='1:1').to_crs(5880)
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 4), layout='constrained')
    for ax, k, title, cmap, mn in zip(axes, ['disagree', 'net_unet_minus_hrnet'], ['(a) Gross spatial disagreement', '(b) Net area: U-Net 2D minus HRNet Lite'], ['YlGnBu', 'RdBu_r'], [0, -26]):
        norm = Normalize(mn, 26)
        geo.assign(value=geo[k] / 1000).plot(column='value', ax=ax, cmap=cmap, norm=norm, lw=0.17, edgecolor='#777')
        ax.set_axis_off()
        ax.set_title(title)
        fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation='horizontal', shrink=0.85, label='Thousand hectares per municipality')
    save_location(fig, F / 'Figure_06_location')


out = F
plt.rcParams.update({'ps.fonttype': 42, 'pdf.fonttype': 42, 'font.family': 'Times New Roman'})

def save(fig, name, formats):
    for ext in formats:
        fig.savefig(out / (name + '.' + ext), dpi=500, facecolor='white', **{'pil_kwargs': {'compression': 'tiff_lzw'}} if ext == 'tif' else {})
    plt.close(fig)

def plot_agreement():
    out.mkdir(parents=True, exist_ok=True)
    pal = ['#e0e0de', '#f8c951', '#ef8c32', '#cb4931', '#ac427f', '#7b58ab', '#424998', '#122b61']
    fig = plt.figure(figsize=(6.3, 8.24))
    ax = fig.add_axes([0.065, 0.305, 0.923, 0.657])
    b = gp.read_file(R / 'data/vector/limits/mt_boundary.gpkg').to_crs(4326)
    b.plot(ax=ax, color='#a7d4bc', edgecolor='none', zorder=-2)
    with rio.open(A / 'maize_vote_count.tif') as s:
        arr = s.read(1, out_shape=(3200, 3450), masked=True)
        ax.imshow(arr, extent=plotting_extent(s), interpolation='nearest', cmap=ListedColormap(pal), norm=BoundaryNorm(np.arange(9) - 0.5, 8), zorder=0)
    b.boundary.plot(ax=ax, color='#444', lw=0.32)
    ax.set(xlim=(-61.75, -50.12), ylim=(-18.16, -7.21), xticks=[-60, -58, -56, -54, -52], yticks=[-18, -16, -14, -12, -10, -8])
    ax.set_aspect(1 / np.cos(np.deg2rad(13)))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{abs(x):g}°W'))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{abs(x):g}°S'))
    ax.tick_params(labelsize=9, length=2, pad=2)
    ax.set_title('(a) Models mapping maize', fontsize=11, pad=4)
    x, y = (-61.42, -17.65)
    x2 = Geod(ellps='WGS84').fwd(x, y, 90, 200000)[0]
    ax.plot([x, x2], [y, y], color='black', lw=1.5)
    ax.text((x + x2) / 2, y + 0.13, '200 km', ha='center', fontsize=8)
    fig.legend(handles=[Patch(facecolor=c, label=str(i)) for i, c in enumerate(pal)] + [Patch(facecolor='#a7d4bc', label='NoData')], ncol=9, loc='center', bbox_to_anchor=(0.51, 0.269), frameon=False, fontsize=9, columnspacing=0.72, handlelength=1, handletextpad=0.3)
    bar = fig.add_axes([0.077, 0.053, 0.26, 0.164])
    v = read('model_agreement_votes').query('votes > 0')
    bar.bar(v.votes, v.pct_union, color=pal[1:])
    bar.set(ylim=(0, 65), xticks=range(1, 8), yticks=[0, 20, 40, 60], ylabel='Area in union (%)', xlabel='Positive votes')
    bar.set_title('(b) Maize union', fontsize=10)
    bar.tick_params(labelsize=8, length=2)
    bar.text(7, 58, f'{v.pct_union.iloc[-1]:.2f}%', ha='center', fontsize=8)
    m = pd.read_csv(T / 'jaccard_matrix.csv', index_col=0)
    ax = fig.add_axes([0.576, 0.037, 0.41, 0.188])
    ax.imshow(m, cmap='Blues', vmin=0.65, vmax=1, aspect='auto')
    ax.set_title('(c) Maize Jaccard index', fontsize=10, pad=3)
    ax.set_yticks(range(7), [f'{i + 1}  {n}' for i, n in enumerate(m.index)], fontsize=8.5)
    ax.set_xticks(range(7), range(1, 8), fontsize=8)
    ax.tick_params(length=0, pad=2)
    for i in range(7):
        for j in range(7):
            x = m.iloc[i, j]
            ax.text(j, i, f'{x:.3f}', ha='center', va='center', color='white' if x > 0.83 else '#111', fontsize=8.3)
    ax.axhline(4.5, color='black', lw=1.1)
    ax.axvline(4.5, color='black', lw=1.1)
    save(fig, 'Figure_07', ['pdf', 'png', 'tif'])
    df = pd.read_csv(V / 'fragmentation/fragmentation_metrics.csv')
    assert len(df) == 7 and set(df.model.tail(2)) == {'XGBoost', 'Random Forest'}
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.2), sharey=True)
    fig.subplots_adjust(left=0.155, right=0.991, bottom=0.19, top=0.965, wspace=0.12)
    for ax, field, label in zip(axes, ['components_per_1000_maize_ha', 'area_pct_components_lt_1ha'], ['Components per 1,000 ha\nof mapped maize', 'Mapped maize area in\ncomponents <1 ha (%)']):
        vals = df[field]
        ax.barh(df.model, vals, color=['#496d82'] * 5 + ['#9a554b'] * 2, height=0.63)
        ax.set_xlim(0, vals.max() * 1.28)
        ax.set_xlabel(label, fontsize=10)
        ax.tick_params(labelsize=9.6, length=2)
        ax.spines[['top', 'right']].set_visible(False)
        for i, val in enumerate(vals):
            ax.text(val + vals.max() * 0.017, i, f'{val:.2f}', va='center', fontsize=9.6)
    axes[0].invert_yaxis()
    save(fig, 'Figure_08', ['png', 'pdf', 'eps'])


if __name__ == "__main__":
    plot_location()
    plot_agreement()
