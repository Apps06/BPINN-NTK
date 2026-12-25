"""Pilot: distortion of the linearized-Laplace predictive by structured GGN approximations.
Reference is the EXACT linearized GGN (no HMC). Same networks and points, PDE residual vs plain regression on u."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
from eng2 import *; import csv; from multiprocessing import Pool
pi=np.pi;X=np.arange(1,81)/81.;T=np.linspace(0,1,41);U0=(1.,0,0,0,0,0,0);g=np.arange(1,11)/11.;IN=np.array([(a,b) for a in g for b in g]);b=np.linspace(0,1,10);o=0*b+1
T2=np.array([(a,c) for a in np.linspace(0,1,7) for c in np.linspace(0,1,7)])
def prob(k,W,sp):
    s=lambda m:np.sin(m*pi*X);bc=[([0.,1.],U0,0.,.01)]
    if k=='poisson1': return Prob(1,W,sp,[(X,(0,0,0,-1.,0,0,0),pi**2*s(1),.05)]+bc,T)
    if k=='poisson3': return Prob(1,W,sp,[(X,(0,0,0,-1.,0,0,0),9*pi**2*s(3)*.3,.05)]+bc,T)
    if k=='advdiff': return Prob(1,W,sp,[(X,(0,1.,0,-.2,0,0,0),pi*np.cos(pi*X)+.2*pi**2*s(1),.05)]+bc,T)
    if k=='react': return Prob(1,W,sp,[(X,(0,0,0,-.2,0,1.,0),.2*pi**2*s(1)+s(1)**3,.05)]+bc,T)
    if k=='burgers': return Prob(1,W,sp,[(X,(0,0,0,-.1,0,0,1.),.1*pi**2*s(1)+pi*s(1)*np.cos(pi*X),.05)]+bc,T)
    if k=='regress1': return Prob(1,W,sp,[(X,U0,s(1),.05)]+bc,T)
    if k=='regress3': return Prob(1,W,sp,[(X,U0,.3*s(3),.05)]+bc,T)
    f=np.sin(pi*IN[:,0])*np.sin(pi*IN[:,1]);E=[(e,U0,0.,.02) for e in(np.c_[0*b,b],np.c_[o,b],np.c_[b,0*b],np.c_[b,o])]
    if k=='poisson2d': return Prob(2,W,sp,[(IN,(0,0,0,-1.,-1.,0,0),2*pi**2*f,.2)]+E,T2)
    if k=='regress2d': return Prob(2,W,sp,[(IN,U0,f,.05)]+E,T2)
def lapcov(J,U,iv): A=J@J.T/iv+np.eye(len(J));JU=J@U.T/iv;return U@U.T/iv-JU.T@np.linalg.solve(A,JU)
def run(a):
    k,W,sp,j=a
    try:
        p=prob(k,W,sp);t,F,gr=p.map(j);r,J=p.jac(t);U=p.ju(t);iv=p.iv;D=p.D;K=lapcov(J,U,iv);d0=np.sqrt(np.diag(K));act=d0>1e-3*d0.max()
        sl=[(0,W*D,W,'c'),(W*D+W,W*W,W,'r'),(W*D+W+W*W+W,W,1,'r')];n=[W*D+W,W*W+W,W+1];st=[0,n[0],n[0]+n[1]]
        def blk(A,l): # layer block reshaped to (rows, d_out, d_in+1)
            s,nw,do,lay=sl[l];w=A[:,s:s+nw];w=w.reshape(len(A),-1,do).transpose(0,2,1) if lay=='c' else w.reshape(len(A),do,-1);return np.concatenate([w,A[:,s+nw:s+nw+do,None]],2)
        M={}
        M['diag']=(U/((J**2).sum(0)+iv))@U.T
        M['layerblock']=sum(lapcov(J[:,s:s+m],U[:,s:s+m],iv) for s,m in zip(st,n))
        M['lastlayer']=lapcov(J[:,st[2]:],U[:,st[2]:],iv)
        kf=0
        for l in range(3):
            G=blk(J,l);V=blk(U,l);L=np.einsum('moi,mpi->op',G,G);R=np.einsum('moi,moj->ij',G,G);eL,uL=np.linalg.eigh(L);eR,uR=np.linalg.eigh(R)
            Q=np.einsum('op,doi,ij->dpj',uL,V,uR);H=1/(np.outer(eL.clip(0),eR.clip(0))/np.trace(L)+iv);kf=kf+np.einsum('dpj,pj,epj->de',Q,H,Q)
        M['kfac']=kf
        w,q=np.linalg.eigh(J@J.T);w,q=w[::-1],q[:,::-1]
        for r_ in(10,20,40): Vk=(q[:,:r_]/np.sqrt(w[:r_])).T@J;Jk=Vk*np.sqrt(w[:r_])[:,None];M[f'lowrank{r_}']=lapcov(Jk,U,iv)
        out=[]
        for m,C in M.items():
            c=np.sqrt(np.maximum(np.diag(C),0));out.append([k,W,p.P,sp,j,m,np.median(c[act]/d0[act]),np.min(c[act]/d0[act]),np.max(c[act]/d0[act]),np.sqrt(np.trace(C)/np.trace(K)),np.linalg.norm(C-K)/np.linalg.norm(K),(r**2).mean(),np.linalg.cond(J@J.T+iv*np.eye(len(J))),(w/(w+iv)).sum()])
        return out
    except Exception as e: print(a,repr(e),flush=True);return []
if __name__=='__main__':
    A=[(k,W,sp,j) for W in(16,32,64) for k in('poisson1','poisson3','advdiff','react','burgers','regress1','regress3','poisson2d','regress2d') for sp in(.1,.2,.4) for j in range(3)]
    f=csv.writer(open('pilot.csv','w',newline=''));f.writerow('problem width P prior seed method med min max trace_ratio cov_err chi cond effdim'.split())
    with Pool(5) as q:
        for R in q.imap_unordered(run,A): f.writerows(R)
