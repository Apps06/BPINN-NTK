"""Small networks. Reference = exact linearized GGN. Structured curvature x {linearized, sampled}."""
import os; os.environ['OPENBLAS_NUM_THREADS']='1'
from eng2 import *; import csv,sys; from multiprocessing import Pool
pi=np.pi;X=np.arange(1,81)/81.;T=np.linspace(0,1,41);U0=(1.,0,0,0,0,0,0);g=np.arange(1,13)/13.;IN=np.array([(a,b) for a in g for b in g]);b=np.linspace(0,1,12);o=0*b+1
T2=np.array([(a,c) for a in np.linspace(0,1,7) for c in np.linspace(0,1,7)])
PDE=('poisson1','poisson3','advdiff','react','burgers','poisson2d','react2d');REG=('regress1','regress3','regress2d')
def prob(k,W,sp):
    s=lambda m:np.sin(m*pi*X);bc=[([0.,1.],U0,0.,.01)];c=np.cos(pi*X)
    if k=='poisson1': return Prob(1,W,sp,[(X,(0,0,0,-1.,0,0,0),pi**2*s(1),.05)]+bc,T)
    if k=='poisson3': return Prob(1,W,sp,[(X,(0,0,0,-1.,0,0,0),2.7*pi**2*s(3),.05)]+bc,T)
    if k=='advdiff': return Prob(1,W,sp,[(X,(0,1.,0,-.2,0,0,0),pi*c+.2*pi**2*s(1),.05)]+bc,T)
    if k=='react': return Prob(1,W,sp,[(X,(0,0,0,-.2,0,1.,0),.2*pi**2*s(1)+s(1)**3,.05)]+bc,T)
    if k=='burgers': return Prob(1,W,sp,[(X,(0,0,0,-.1,0,0,1.),.1*pi**2*s(1)+pi*s(1)*c,.05)]+bc,T)
    if k=='regress1': return Prob(1,W,sp,[(X,U0,s(1),.05)]+bc,T)
    if k=='regress3': return Prob(1,W,sp,[(X,U0,.3*s(3),.05)]+bc,T)
    f=np.sin(pi*IN[:,0])*np.sin(pi*IN[:,1]);E=[(e,U0,0.,.02) for e in(np.c_[0*b,b],np.c_[o,b],np.c_[b,0*b],np.c_[b,o])]
    if k=='poisson2d': return Prob(2,W,sp,[(IN,(0,0,0,-1.,-1.,0,0),2*pi**2*f,.1)]+E,T2)
    if k=='react2d': return Prob(2,W,sp,[(IN,(0,0,0,-.5,-.5,1.,0),pi**2*f+f**3,.1)]+E,T2)
    if k=='regress2d': return Prob(2,W,sp,[(IN,U0,f,.05)]+E,T2)
def jets(p,t):
    """per row: layer inputs a[l] (M,S,din+1) and output cotangents z[l] (M,S,dout); S = value, d/dx_k, Laplacian. G_m = sum_s z a^T."""
    D,W,M=p.D,p.W,p.M;S=D+2;i=0;W1=t[:W*D].reshape(D,W).T;b1=t[W*D:W*D+W];q=W*D+W;W2=t[q:q+W*W].reshape(W,W);b2=t[q+W*W:q+W*W+W];q+=W*W+W;w3=t[q:q+W]
    x=p.X[:,:D];a1=np.zeros((M,S,D+1));a1[:,0,:D]=x;a1[:,0,D]=1
    for k in range(D): a1[:,1+k,k]=1
    def act(z): h=np.tanh(z[:,0]);s1=1-h*h;s2=-2*h*s1;s3=-2*s1*s1-2*h*s2;H=np.empty_like(z);H[:,0]=h;H[:,1:-1]=s1[:,None]*z[:,1:-1];H[:,-1]=s1*z[:,-1]+s2*(z[:,1:-1]**2).sum(1);return H,(s1,s2,s3)
    def back(z,c,Hb): s1,s2,s3=c;Z=np.empty_like(z);d=z[:,1:-1];Z[:,-1]=s1*Hb[:,-1];Z[:,1:-1]=s1[:,None]*Hb[:,1:-1]+2*s2[:,None]*d*Hb[:,-1:];Z[:,0]=s1*Hb[:,0]+(s2[:,None]*d*Hb[:,1:-1]).sum(1)+(s3*(d**2).sum(1)+s2*z[:,-1])*Hb[:,-1];return Z
    e=np.zeros((M,S,1));e[:,0]=1
    z1=a1@np.c_[W1,b1].T;H1,c1=act(z1);a2=np.concatenate([H1,e],2);z2=a2@np.c_[W2,b2].T;H2,c2=act(z2);a3=np.concatenate([H2,e],2);u=H2[:,0]@w3+t[-1];ux=H2[:,1]@w3
    A,w=p.A,p.w;C=np.zeros((M,S));C[:,0]=w*(A[:,0]+3*A[:,5]*u*u+A[:,6]*ux);C[:,1]=w*(A[:,1]+A[:,6]*u)
    if D==2: C[:,2]=w*A[:,2];assert np.allclose(A[:,3],A[:,4])
    C[:,-1]=w*A[:,3];z3b=C[:,:,None];z2b=back(z2,c2,z3b*w3);z1b=back(z1,c1,z2b@W2);return [a1,a2,a3],[z1b,z2b,z3b]
def lapcov(J,U,iv): A=J@J.T/iv+np.eye(len(J));JU=J@U.T/iv;return U@U.T/iv-JU.T@np.linalg.solve(A,JU)
def run(a):
    k,W,sp,j=a
    try:
        p=prob(k,W,sp);t,F,gr=p.map(j);r,J=p.jac(t);U=p.ju(t);iv=p.iv;D=p.D;K=lapcov(J,U,iv);d0=np.sqrt(np.diag(K));act=d0>.05*d0.max();L=p.lap(t);g=np.random.default_rng(j);n=200
        sl=[(0,W*D,W,'c'),(W*D+W,W*W,W,'r'),(W*D+W+W*W+W,W,1,'r')]
        def blk(A,l): s,nw,do,lay=sl[l];w=A[:,s:s+nw];w=w.reshape(len(A),-1,do).transpose(0,2,1) if lay=='c' else w.reshape(len(A),do,-1);return np.concatenate([w,A[:,s+nw:s+nw+do,None]],2)
        def put(B,l,d): s,nw,do,lay=sl[l];B[:,s:s+nw]=(d[:,:,:-1].transpose(0,2,1) if lay=='c' else d[:,:,:-1]).reshape(len(d),-1);B[:,s+nw:s+nw+do]=d[:,:,-1]
        aa,zz=jets(p,t);ej=max(np.linalg.norm(np.einsum('msi,msj->mij',zz[l],aa[l])-blk(J,l))/np.linalg.norm(blk(J,l)) for l in range(3))
        inn=p.w<p.w.max() if k in PDE else p.w<0;S=D+2;Z=g.standard_normal((n,p.P));C={};Dr={}
        C['exact']=K;Dr['exact']=p.draw(L,Z)
        dg=(J**2).sum(0)+iv;C['diag']=(U/dg)@U.T;Dr['diag']=Z/np.sqrt(dg)
        s0=sl[2][0];C['lastlayer']=lapcov(J[:,s0:],U[:,s0:],iv);H=J[:,s0:].T@J[:,s0:]+iv*np.eye(W+1);q=np.zeros((n,p.P));q[:,s0:]=np.linalg.solve(np.linalg.cholesky(H).T,Z[:,s0:].T).T;Dr['lastlayer']=q
        for m in('block','tnt','kfac'): C[m]=0;Dr[m]=np.zeros((n,p.P))
        for l in range(3):
            G=blk(J,l);V=blk(U,l);do,di=G.shape[1:];Z_=g.standard_normal((n,do,di));f=lambda x:x.reshape(len(x),-1)
            C['block']=C['block']+lapcov(f(G),f(V),iv)
            eps=g.standard_normal((n,p.M));Jl=f(G);y=f(Z_)/np.sqrt(iv);put(Dr['block'],l,(y-np.linalg.solve(Jl@Jl.T/iv+np.eye(p.M),(y@Jl.T+eps).T).T@Jl/iv).reshape(n,do,di))
            LL=np.einsum('moi,mpi->op',G,G);R=np.einsum('moi,moj->ij',G,G);eL,uL=np.linalg.eigh(LL);eR,uR=np.linalg.eigh(R);h=np.outer(eL.clip(0),eR.clip(0))/np.trace(LL)+iv
            Q=np.einsum('op,doi,ij->dpj',uL,V,uR);C['tnt']=C['tnt']+np.einsum('dpj,pj,epj->de',Q,1/h,Q);put(Dr['tnt'],l,np.einsum('op,npj,ij->noi',uL,Z_/np.sqrt(h),uR))
            H=iv*np.eye(do*di)                       # KFAC-expand, one Kronecker term per loss (interior, boundary)
            for gmask,sc in((inn,S),(~inn,1)):
                if gmask.any(): a_,z_=aa[l][gmask][:,:sc].reshape(-1,di),zz[l][gmask][:,:sc].reshape(-1,do);H+=np.kron(z_.T@z_,a_.T@a_)/len(a_)
            c=np.linalg.cholesky(H);y=np.linalg.solve(c,f(V).T);C['kfac']=C['kfac']+y.T@y;put(Dr['kfac'],l,np.linalg.solve(c.T,f(Z_).T).T.reshape(n,do,di))
        w,q=np.linalg.eigh(J@J.T);w,q=w[::-1],q[:,::-1];ok=w>1e-12*w[0]
        for r_ in(5,10,20,40): i=np.arange(len(w))<r_;i&=ok;C[f'lowrank{r_}']=lapcov(q[:,i].T@J,U,iv)
        out=[];sd=np.sqrt(np.trace(K));u0=p.u(t);ed=(w.clip(0)/(w.clip(0)+iv)).sum();N1=float((r**2).mean())
        for m,c in C.items():
            v=np.sqrt(np.maximum(np.diag(c),0));row=[k,W,p.P,sp,j,m,np.sqrt(np.trace(c))/sd,np.min(v[act]/d0[act]),np.max(v[act]/d0[act]),np.linalg.norm(c-K)/np.linalg.norm(K)]
            if m in Dr: d=Dr[m];nl=np.sqrt(np.var([p.u(t+x) for x in d],0,ddof=1).sum());ln=np.sqrt(np.var(d@U.T,0,ddof=1).sum());row+=[ln/sd,nl/sd,nl/ln,np.median([(p.res(t+x)**2).mean() for x in d])]
            else: row+=['']*4
            out.append(row+[N1,ed,sd/np.sqrt(len(K)),np.sqrt(np.mean(u0**2)),gr,ej])
        return out
    except Exception as e: print(a,repr(e),flush=True);return []
HD='problem width P prior seed method lin lin_min lin_max cov_err lin_mc sampled self resid chi effdim sd_exact signal grad jeterr'.split()
if __name__=='__main__':
    A=[(k,W,sp,j) for W in(16,32,64) for sp in(.1,.2,.4) for j in range(5) for k in PDE+REG]
    if len(sys.argv)>2: A=[('poisson1',16,.2,0),('burgers',16,.2,0),('react2d',32,.2,0),('regress1',16,.2,0)]
    f=open('grid.csv' if len(sys.argv)<3 else 'test.csv','w',newline='');wr=csv.writer(f);wr.writerow(HD)
    with Pool(int(sys.argv[1])) as q:
        for R in q.imap_unordered(run,A): wr.writerows(R);f.flush()
    print('GRID DONE')
