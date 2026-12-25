"""Function-space penalties lam*|Du|^2 added to the GGN precision at a fixed MAP: do they fix sampling?"""
from grid import *
def one(a):
    k,j,nm,lam=a;p=prob(k,32,.2);t,F,_=p.map(j);r,J=p.jac(t);U=p.ju(t);x=np.linspace(0,1,201);h=1e-4
    q=Prob(1,32,.2,[(x,U0,0.,1.)],x);Ju=q.ju(t)
    if nm=='u': E=Ju/np.sqrt(201)
    else: # derivative operators through the residual Jacobian of -d/dx or -d2/dx2 rows
        c=(0,1.,0,0,0,0,0) if nm=='du' else (0,0,0,1.,0,0,0);E=Prob(1,32,.2,[(x,c,0.,1.)],x).jac(t)[1]/np.sqrt(201)
    Jp=np.r_[J,np.sqrt(lam)*E];iv=p.iv;K0=lapcov(J,U,iv);K=lapcov(Jp,U,iv);g=np.random.default_rng(j);n=200;z=g.standard_normal((n,p.P))/np.sqrt(iv);d=z-np.linalg.solve(Jp@Jp.T/iv+np.eye(len(Jp)),(z@Jp.T+g.standard_normal((n,len(Jp)))).T).T@Jp/iv
    return k,j,nm,lam,np.sqrt(np.trace(K)/np.trace(K0)),np.sqrt(np.var([p.u(t+v) for v in d],0,ddof=1).sum()/np.trace(K0)),np.median([(p.res(t+v)**2).mean() for v in d]),1-(np.trace(np.linalg.solve(Jp@Jp.T/iv+np.eye(len(Jp)),Jp@Jp.T/iv)))/p.P
if __name__=='__main__':
    A=[(k,j,nm,l) for k in('poisson1','burgers') for nm in('u','du','ddu') for l in(0.,1e2,1e4,1e6) for j in range(3)]
    with Pool(3) as q: R=q.map(one,A,chunksize=1)
    import json;json.dump(R,open('penalty.json','w'))
    for k in('poisson1','burgers'):
        for nm in('u','du','ddu'): print(k,nm,[(l,*[round(float(np.median([r[i] for r in R if r[:1]==(k,) and r[2]==nm and r[3]==l])),3) for i in(4,5,6,7)]) for l in(0.,1e2,1e4,1e6)])
