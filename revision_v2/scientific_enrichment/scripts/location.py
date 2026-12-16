from base import T, pd, np, save

def read(n):
    return pd.read_csv(T / (n + '.csv'))

def run():
 p=read('municipal_patterns');code=p.code.to_numpy(int);u=(code&1)>0;h=(code&16)>0;p['only_unet']=p.ha*(u&~h);p['only_hrnet']=p.ha*(h&~u);p['both']=p.ha*(u&h)
 a=p.groupby('municipality')[['only_unet','only_hrnet','both']].sum();a['disagree']=a.only_unet+a.only_hrnet;a['net_unet_minus_hrnet']=a.only_unet-a.only_hrnet;a['within_municipality_offset']=a.disagree-a.net_unet_minus_hrnet.abs();a['jaccard']=a.both/(a.both+a.disagree).replace(0,np.nan)
 save(a.sort_values('disagree',ascending=False).reset_index(),'unet_hrnet_location')

if __name__ == '__main__':
 run()
