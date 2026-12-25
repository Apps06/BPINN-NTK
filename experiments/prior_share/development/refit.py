import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from suite import *
import csv
def rank(p,t):
    a=np.linalg.svd(np.r_[p.jac(t)[1],p.ju(t)],compute_uv=False)
    return (a[:,None]>a[0]*np.array([1e-5,1e-6,1e-7])).sum(0)
with open('fits.csv','w',newline='') as f:
    out=csv.writer(f)
    out.writerow('key seed omega sd contraction effdim rank5 rank6 rank7 gradient errJ errG errK errK2'.split())
    for k,(_,make) in CF.items():
        p=make()
        for j in range(3):
            r=np.random.default_rng(j); t,F,g=p.map(j); L=p.lap(t); om,_,_,K,K2=omega(p,L); U=p.ju(t);J=L['J']
            V=np.linalg.solve(J.T@J+p.iv*np.eye(p.P),U.T)
            d=rank(p,t)/np.mean([rank(p,t+.1*p.sp*r.standard_normal(p.P)) for _ in range(5)],0)
            x=p.init(j);v=r.standard_normal(p.P);v/=np.linalg.norm(v);h=1e-5
            fd=(p.res(x+h*v)-p.res(x-h*v))/(2*h); fg=(p.U(x+h*v)[0]-p.U(x-h*v)[0])/(2*h)
            rel=lambda a,b:np.linalg.norm(a-b)/np.linalg.norm(b)
            out.writerow([k,j,om,np.sqrt(np.trace(K)/len(K)),np.trace(K)/np.sum(U**2)*p.iv,(L['s2']/(L['s2']+p.iv)).sum(),*d,g,rel(p.jac(x)[1]@v,fd),rel(p.U(x)[1]@v,fg),rel(K,U@V),rel(K2,p.iv*V.T@V)])
            f.flush()
        print(k,flush=True)
