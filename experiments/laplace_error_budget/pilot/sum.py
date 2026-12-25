import csv,numpy as np,collections
R=list(csv.DictReader(open('pilot.csv')));f=lambda r,k:float(r[k]);c=collections.defaultdict(list)
for r in R: c[(r['problem'],r['method'])].append((f(r,'trace_ratio'),f(r,'cov_err')))
ms=['diag','layerblock','kfac','lastlayer','lowrank10','lowrank20','lowrank40'];print('%-10s'%'',*['%16s'%m for m in ms])
for p in dict.fromkeys(r['problem'] for r in R):
    print('%-10s'%p,*['%6.2f[%4.1f,%4.0f]'%(np.nanmedian([a for a,_ in c[p,m]]),np.nanmin([a for a,_ in c[p,m]]),np.nanmax([a for a,_ in c[p,m]])) for m in ms],len(c[p,'diag']))
