from meth import *; import pickle; from multiprocessing import Pool
# plain regression: no differential operator. gap = width of the interval without data
RG={}
def reg(gap,sp,W=16):
    n=24;lo=(1-gap)/2;x=np.r_[np.linspace(0,lo,n//2),np.linspace(1-lo,1,n//2)] if gap>0 else np.linspace(0,1,n)
    y=np.sin(2*pi*x)*.5+.05*np.random.default_rng(1).standard_normal(n)
    return Prob(1,W,sp,[(x,Uc,y,.05)],T1)
for sp in(.5,1.):
    for g in(0.,.2,.4,.6,.8): RG[(g,sp,16)]=lambda g=g,sp=sp:reg(g,sp)
for g in(0.,.4,.8): RG[(g,.5,32)]=lambda g=g:reg(g,.5,32)
def go(a):
    k,j=a;fn='sv/r_%s_%s_%s_%d.pkl'%(*k,j)
    if os.path.exists(fn): return
    p=RG[k]();t,F,g=p.map(j);L=p.lap(t);rng=np.random.default_rng(j);th,st=p.hmc(L,rng.standard_normal(p.P),700,3000,3,77*(j+1),maxl=600)
    om=omega(p,L);o=dict(F=np.array([p.u(x) for x in th]),u=p.u(t),K=om[3],om=om[:2],omx=om[2],chi=(L['r']**2).mean(),tn=np.linalg.norm(t)/p.sp,st=st)
    if j<3: o['rmap']=np.array([p.u(x) for x in rmap(p,L,400,rng)])
    print(k,j,round(om[0],3),flush=True)
    pickle.dump(o,open(fn,'wb'))
if __name__=='__main__':
    with Pool(2) as P: P.map(go,[(k,j) for k in RG for j in range(4)],chunksize=1)
