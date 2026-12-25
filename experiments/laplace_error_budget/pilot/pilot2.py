"""Which step breaks Laplace: curvature structure (exact/KFAC/diag, linearized) or nonlinear sampling?
Ratios are RMS predictive SD over the exact linearized GGN. 'self' = sampled SD / own linearized SD: the check a user can run."""
from pilot import *
def run2(a):
    k,W,sp,j=a
    p=prob(k,W,sp);t,F,gr=p.map(j);r,J=p.jac(t);U=p.ju(t);iv=p.iv;D=p.D;K=lapcov(J,U,iv);L=p.lap(t);g=np.random.default_rng(j);n=200;u0=p.u(t)
    sl=[(0,W*D,W,'c'),(W*D+W,W*W,W,'r'),(W*D+W+W*W+W,W,1,'r')];Z=g.standard_normal((n,p.P))
    dr={'exact':p.draw(L,Z),'diag':Z/np.sqrt((J**2).sum(0)+iv)};ll=np.zeros((n,p.P));s0=W*D+W+W*W+W;H=J[:,s0:].T@J[:,s0:]+iv*np.eye(W+1);ll[:,s0:]=Z[:,s0:]@np.linalg.inv(np.linalg.cholesky(H));dr['last']=ll
    kf=np.zeros((n,p.P))
    for s,nw,do,lay in sl:
        w=J[:,s:s+nw];w=w.reshape(len(J),-1,do).transpose(0,2,1) if lay=='c' else w.reshape(len(J),do,-1);G=np.concatenate([w,J[:,s+nw:s+nw+do,None]],2)
        eL,uL=np.linalg.eigh(np.einsum('moi,mpi->op',G,G));eR,uR=np.linalg.eigh(np.einsum('moi,moj->ij',G,G))
        z=g.standard_normal((n,do,G.shape[2]))/np.sqrt(np.outer(eL.clip(0),eR.clip(0))/eL.clip(0).sum()+iv);d=np.einsum('op,npj,ij->noi',uL,z,uR)
        kf[:,s:s+nw]=(d[:,:,:-1].transpose(0,2,1) if lay=='c' else d[:,:,:-1]).reshape(n,-1);kf[:,s+nw:s+nw+do]=d[:,:,-1]
    dr['kfac']=kf;o=[];sd=np.sqrt(np.trace(K))
    for m,d in dr.items():
        nl=np.sqrt(np.var([p.u(t+x) for x in d],0,ddof=1).sum());ln=np.sqrt(np.var(d@U.T,0,ddof=1).sum());R=np.mean([(p.res(t+x)**2).mean() for x in d]);o.append((k,W,m,ln/sd,nl/sd,nl/ln,R,(r**2).mean()))
    return o
if __name__=='__main__':
    ks=('poisson1','react','burgers','advdiff','poisson2d','regress1','regress2d');A=[(k,W,.2,j) for W in(16,32) for k in ks for j in range(3)]
    with Pool(4) as q: R=[x for o in q.map(run2,A,chunksize=1) for x in o]
    print('%-10s %-6s %10s %10s %10s %12s'%('problem','method','linear','sampled','self','resid'))
    for k in ks:
        for m in('exact','kfac','diag','last'): print('%-10s %-6s'%(k,m),*['%10.2f'%np.median([x[i] for x in R if x[0]==k and x[2]==m]) for i in(3,4,5,6)])
