# exact second-order kappa vs sigma_p: retrained MAP vs frozen MAP; also kappa from alpha-window fits (repo protocol)
from lib2 import *; import pickle
SG=np.array([.05,.1,.2,.4,.8]); n=2000; fine=np.array([.05,.07,.1,.14,.2,.28,.4,.57,.8])
def second(p,t,L,Z,Ju,u0):
    D=Z@L.T; h=1e-3; q=np.array([(p.u(t+h*x)+p.u(t-h*x)-2*u0)/h**2 for x in D]); return D,D@Ju.T,.5*q
def kap(l,q):
    a=np.linalg.norm(q,axis=1).mean()/np.linalg.norm(l,axis=1).mean(); b=np.sqrt((q**2).sum(1).mean()/(l**2).sum(1).mean()); c=np.sqrt(q.var(0).sum()/(l.var(0).sum())); return a,b,c
def tau(p,t,D,Ju,u0,al):
    o=[]
    for a in al:
        s=np.sqrt(a); X=D[:200]*s; f=np.array([p.u(t+x) for x in X]); l=X@Ju.T; o.append(np.linalg.norm(f-u0-l,axis=1).mean()/np.linalg.norm(l,axis=1).mean())
    return np.array(o)
res=[]
for seed in range(5):
    Z=np.random.default_rng(seed).standard_normal((n,321))
    froz=None
    for s in fine:
        p=P('poisson0',n_int=120,sprior=s); t,U,g=p.map(seed); r,J,S,L=p.lap(t); Ju=p.ju(t); u0=p.u(t); D,l,q=second(p,t,L,Z,Ju,u0); k=kap(l,q)
        w=tau(p,t,D,Ju,u0,[1e-3,1e-2,1e-1,1.]); kw=np.exp(np.polyfit(np.log([1e-3,1e-2,1e-1,1.]),np.log(w),1)[1])
        fg=np.logspace(-8,-.5,16); tf=tau(p,t,D,Ju,u0,fg); i=np.where((tf[:-1]<1)&(tf[1:]>=1))[0]; as_=np.exp(np.interp(0,np.log(tf[i[0]:i[0]+2]),np.log(fg[i[0]:i[0]+2]))) if len(i) else np.nan
        res.append(dict(kind='retrained',seed=seed,s=s,k=k,kw=kw,astar=as_,fit=np.abs(u0-p.exact(XT)).max(),taus=w,g=g,chi=(r**2).mean()))
        if s==.2: froz=t
    for s in fine:
        p=P('poisson0',n_int=120,sprior=s); r,J,S,L=p.lap(froz); Ju=p.ju(froz); u0=p.u(froz); D,l,q=second(p,froz,L,Z,Ju,u0); res.append(dict(kind='frozen',seed=seed,s=s,k=kap(l,q)))
pickle.dump(res,open('expo.pkl','wb'))
for kind in('retrained','frozen'):
    R=[r for r in res if r['kind']==kind]; A=np.array([[ [r['k'] for r in R if r['seed']==k and r['s']==s][0] for s in fine] for k in range(5)]); x=np.log(fine)
    for c,nm in enumerate(('mean-norm','RMS','centred')):
        sl=[np.polyfit(x,np.log(A[k,:,c]),1)[0] for k in range(5)]; loc=(np.diff(np.log(A[:,:,c]),axis=1)/np.diff(x)); print(kind,nm,'slope %.3f +- %.3f'%(np.mean(sl),np.std(sl,ddof=1)/5**.5),'local',loc.mean(0).round(2),'max',loc.max().round(3))
R=[r for r in res if r['kind']=='retrained']
for key in('kw','astar'):
    B=np.array([[ [r[key] for r in R if r['seed']==k and r['s']==s][0] for s in fine] for k in range(5)]); sl=[np.polyfit(x[~np.isnan(B[k])],np.log(B[k][~np.isnan(B[k])]),1)[0] for k in range(5)]; print(key,'slope',np.mean(sl).round(3),'+-',(np.std(sl,ddof=1)/5**.5).round(3),'local',np.nanmean(np.diff(np.log(B),axis=1)/np.diff(x),axis=0).round(2),B.mean(0))
print('taus s=.8',[r['taus'].round(1) for r in R if r['s']==.8][0],'k',[r['k'][0].round(1) for r in R if r['s']==.8]); print('fit',[ [round(r['fit'],5) for r in R if r['s']==s][0] for s in fine],'g',max(r['g'] for r in R))
