from new import *
from suite import CF
for k in('Darcy|full','AdvDiff|full','Wave|full','AdvDiff2|full'):
    p=N[k]();t,F,g=p.map(0);L=p.lap(t);a=time.time();o,st=p.hmc(L,np.random.default_rng(0).standard_normal(p.P),300,100,1,9,traj=2.,maxl=1000);print(k,'ms/it',(time.time()-a)/400*1e3,'acc eps div leaps',st,flush=True)
