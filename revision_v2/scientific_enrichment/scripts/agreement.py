from base import *
from rasterio.features import rasterize
from contextlib import ExitStack
from rasterio.windows import bounds,transform
from itertools import combinations
import matplotlib.pyplot as plt

def run():
 M,names,paths=verified_maps()
 mun=gp.read_file(munfile).to_crs(4326).sort_values('NM_MUN').reset_index(drop=True)
 assert len(mun)==141
 with ExitStack() as st:
  sources=[st.enter_context(rio.open(p)) for p in paths]; src=sources[0]
  for s,m,p in zip(sources,M,paths):
   assert p.is_relative_to(V/'experiment_v2/inference') and p.name.endswith('0p50_mt.tif')
   assert s.shape==src.shape and s.transform==src.transform and s.crs==src.crs and s.count==1 and s.nodata==255 and s.dtypes==('uint8',) and s.crs.to_epsg()==4326 and s.mask_flag_enums[0]==[rio.enums.MaskFlags.nodata]
  cfg=dict(driver='GTiff',count=1,dtype='uint8',nodata=255,crs=src.crs,tiled=True,blockxsize=256,blockysize=256,compress='lzw',BIGTIFF='IF_SAFER')
  w=geodesic_row_pixel_areas(src)/10000
  rows=range(0,src.height,512);histo=np.zeros(128,'int64');municip=np.zeros((142,128));pixel_total=0
  for y in rows:
   stripe=C/f'bits_{y}.tif'; ck=C/f'counts_{y}.npz'
   if not (ck.exists() and stripe.exists()):
    h=min(512,src.height-y); win=Window(0,y,src.width,h); tr=transform(win,src.transform)
    indexes=sorted(mun.sindex.query(box(*bounds(win,src.transform)),predicate='intersects'))
    ids=rasterize([(mun.geometry[i],i+1) for i in indexes],out_shape=(h,src.width),transform=tr,fill=0,dtype='uint8') if indexes else np.zeros((h,src.width),'uint8')
    area=np.zeros_like(municip);num=np.zeros(128,'int64')
    with rio.open(stripe,'w',height=h,width=src.width,transform=tr,**cfg) as out:
     for x in range(0,src.width,2048):
      wide=min(2048,src.width-x); v=Window(x,y,wide,h); pattern=np.zeros((h,wide),'uint8')
      for j,s in enumerate(sources):
       a=s.read(1,window=v); assert not ((a>1)&(a!=255)).any()
       if j==0:mask=a!=255
       else:assert np.array_equal(mask,a!=255),'Different valid masks: stop before summarising'
       pattern|=(a&1)<<j
      num+=np.bincount(pattern[mask],minlength=128)
      packed=ids[:,x:x+wide].astype('int32')*128+pattern
      area+=np.bincount(packed[mask],weights=np.broadcast_to(w[y:y+h,None],mask.shape)[mask],minlength=142*128).reshape(142,128)
      pattern[~mask]=255;out.write(pattern,1,window=Window(x,0,wide,h))
    np.savez(ck,area=area,num=num)
   with np.load(ck) as z:municip+=z['area'];histo+=z['num']
   if y%5120==0:print('row',y,flush=True)
  ha=municip.sum(axis=0);code=np.arange(128);area=lambda m:ha[m].sum()
  for j,m in enumerate(M):
   pos=(code&(1<<j))!=0;assert histo[pos].sum()==m['state_pixels'] and abs(area(pos)-m['state_area_ha'])<.01
  save(pd.DataFrame(dict(code=code,pixels=histo,ha=ha)),'joint_patterns')
  long=pd.DataFrame(municip,index=['UNASSIGNED']+mun.NM_MUN.tolist(),columns=code).rename_axis('municipality').reset_index().melt(id_vars='municipality',var_name='code',value_name='ha')
  save(long[long.ha>0],'municipal_patterns')
  vt=votes[:128];den=area(vt>0)
  save(pd.DataFrame([dict(votes=k,ha=area(vt==k),pixels=histo[vt==k].sum(),pct_state=100*area(vt==k)/ha.sum(),pct_union=(100*area(vt==k)/den if k else np.nan)) for k in range(8)]),'votes')
  fam=pd.DataFrame(dict(nn=NN[:128],trees=PP[:128],ha=ha)).groupby(['nn','trees'],as_index=False).sum();fam['network_fraction']=fam.nn/5;fam['tree_fraction']=fam.trees/2;save(fam,'family_overlap')
  pairs=[];matrix=np.eye(7)
  for i,j in combinations(range(7),2):
   a=(code&(1<<i))!=0;b=(code&(1<<j))!=0
   inter=area(a&b);un=area(a|b);dif=area(a^b);matrix[i,j]=matrix[j,i]=inter/un
   pairs.append(dict(model_A=names[i],model_B=names[j],group='seg-seg' if j<5 else ('tree-tree' if i>=5 else 'cross'),intersection_ha=inter,union_ha=un,only_A_ha=area(a&~b),only_B_ha=area(b&~a),disagree_ha=dif,jaccard=inter/un,dice=2*inter/(area(a)+area(b)),global_agreement=1-dif/ha.sum()))
  save(pd.DataFrame(pairs),'pairs');pd.DataFrame(matrix,index=names,columns=names).to_csv(T/'jaccard_matrix.csv')
  fields={'joint_model_bits':bits,'maize_vote_count':votes,'symmetric_minority_votes':np.minimum(votes,7-votes),'network_agreement_pct':NN*20,'tree_agreement_pct':PP*50}
  for key,lut in fields.items():
   lut=lut.copy();lut[255]=255
   if tif(key).exists():continue
   tmp=tif(key).with_suffix('.partial.tif')
   with rio.open(tmp,'w',height=src.height,width=src.width,transform=src.transform,**cfg) as out:
    for y in rows:
     with rio.open(C/f'bits_{y}.tif') as stripe:out.write(lut[stripe.read(1)],1,window=Window(0,y,src.width,stripe.height))
    out.set_band_description(1,key)
   tmp.replace(tif(key))
 with rio.open(tif('maize_vote_count')) as d:
  a=d.read(1,out_shape=(785,838),masked=True)
  from rasterio.plot import plotting_extent
  fig,ax=plt.subplots(1,2,figsize=(11,5));im=ax[0].imshow(a,interpolation='nearest',extent=plotting_extent(d),cmap='viridis',vmin=-.5,vmax=7.5);fig.colorbar(im,ax=ax[0],ticks=range(8),label='Maize votes');ax[0].set(xlabel='Longitude',ylabel='Latitude');ax[1].bar(range(8),[area(vt==k)/1e6 for k in range(8)]);ax[1].set(yscale='log',xlabel='Maize votes',ylabel='Million ha (log scale)');fig.tight_layout();fig.savefig(F/'state_votes.png',dpi=180);plt.close(fig)
 fig,ax=plt.subplots(figsize=(7,6));im=ax.imshow(matrix,vmin=matrix.min(),vmax=1,cmap='Blues');ax.set_xticks(range(7),names,rotation=45,ha='right');ax.set_yticks(range(7),names)
 for i in range(7):
  for j in range(7):ax.text(j,i,f'{matrix[i,j]:.2f}',ha='center',va='center',color='white' if matrix[i,j]>.93 else 'black')
 fig.colorbar(im,label='Jaccard');fig.tight_layout();fig.savefig(F/'jaccard.png',dpi=160);plt.close(fig)
if __name__=='__main__':run()
