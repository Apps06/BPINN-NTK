"""Why diagonal samples stay near the tangent: share of prior weight variance each curvature keeps, tr(Sigma_m)/(P sigma_p^2)."""
from grid import *; import json
def one(a):
    k,j=a;W=32;p=prob(k,W,.2);t,F,_=p.map(j);r,J=p.jac(t);iv=p.iv;P=p.P;D=p.D;o=dict(k=k,j=j)
    w=np.linalg.eigvalsh(J@J.T).clip(0);o['exact']=1-(w/(w+iv)).sum()/P;o['diag']=float((iv/((J**2).sum(0)+iv)).mean())
    sl=[(0,W*D+W),(W*D+W,W*D+W+W*W+W),(W*D+W+W*W+W,P)];b=0
    for s,e in sl: w=np.linalg.eigvalsh(J[:,s:e]@J[:,s:e].T).clip(0);b+=e-s-(w/(w+iv)).sum()
    o['block']=b/P;aa,zz=jets(p,t);tn=0
    for l in range(3):
        L=sum(1 for _ in ()) ;G=np.einsum('msi,msj->mij',zz[l],aa[l]);LL=np.einsum('moi,mpi->op',G,G);R=np.einsum('moi,moj->ij',G,G);h=np.outer(np.linalg.eigvalsh(LL).clip(0),np.linalg.eigvalsh(R).clip(0))/np.trace(LL);tn+=(iv/(h+iv)).sum()
    o['tnt']=tn/P;o['lastlayer']=float((W+1-(lambda w:(w/(w+iv)).sum())(np.linalg.eigvalsh(J[:,sl[2][0]:]@J[:,sl[2][0]:].T).clip(0)))/P);return o
if __name__=='__main__':
    with Pool(2) as q: R=q.map(one,[(k,j) for k in PDE+REG for j in range(5)],chunksize=1)
    json.dump(R,open('mech.json','w'))
    for k in PDE+REG: print(k,{m:round(float(np.median([r[m] for r in R if r['k']==k])),3) for m in('exact','block','tnt','diag','lastlayer')},flush=True)
