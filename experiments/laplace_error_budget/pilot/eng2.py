import ctypes as C,numpy as np,os,time
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from scipy.optimize import minimize
dp=C.POINTER(C.c_double)
class Pb(C.Structure): _fields_=[(n,C.c_int) for n in('W','D','M','r')]+[('iv',C.c_double)]+[(n,dp) for n in('X','A','y','w')]
def d(a): return a.ctypes.data_as(dp)
LIB={w:C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),f'libeng2_{w}.so')) for w in(16,32,64,128)}
for lib in LIB.values():
    lib.energy.restype=C.c_double
    lib.hmc.argtypes=[C.POINTER(Pb),dp,dp,dp,C.c_double,dp,C.c_int,C.c_int,C.c_int,C.c_double,C.c_int,C.c_uint64,dp,dp]
ca=np.ascontiguousarray
class Prob:
    """rows: list of (x, coef7, y, sigma); coef=(u,ux,uy,uxx,uyy,u^3,u*ux)"""
    def __init__(s,D,W,sp,rows,XT):
        X,A,y,w=[],[],[],[]
        for x,c,v,sg in rows:
            x=np.atleast_2d(np.asarray(x,float)); x=x.T if D==1 and x.shape[0]==1 else x
            n=len(x); X.append(np.c_[x,np.zeros(n)] if D==1 else x); A.append(np.tile(np.asarray(c,float),(n,1))); y.append(np.broadcast_to(v,(n,)).astype(float)); w.append(np.full(n,1/sg))
        s.X,s.A,s.y,s.w=[ca(np.concatenate(q)) for q in(X,A,y,w)]; s.D,s.W,s.sp=D,W,sp; s.M=len(s.y); s.P=W*D+W+W*W+2*W+1; s.iv=1/sp**2
        XT=np.asarray(XT,float); s.XT=ca(np.c_[XT,np.zeros(len(XT))] if XT.ndim==1 else XT)
        s.c=Pb(W=W,D=D,M=s.M,r=0,iv=s.iv,X=d(s.X),A=d(s.A),y=d(s.y),w=d(s.w))
    def U(s,t): g=np.empty(s.P); return LIB[s.W].energy(C.byref(s.c),d(ca(t)),d(g)),g
    def res(s,t): r=np.empty(s.M); LIB[s.W].residual(C.byref(s.c),d(ca(t)),d(r)); return r
    def jac(s,t): r=np.empty(s.M);J=np.empty((s.M,s.P)); LIB[s.W].jac(C.byref(s.c),d(ca(t)),d(r),d(J)); return r,J
    def u(s,t): o=np.empty(len(s.XT)); LIB[s.W].field(C.byref(s.c),d(ca(t)),d(s.XT),len(o),d(o)); return o
    def ju(s,t): J=np.empty((len(s.XT),s.P)); LIB[s.W].field_jac(C.byref(s.c),d(ca(t)),d(s.XT),len(J),d(J)); return J
    def init(s,seed):
        r=np.random.default_rng(10_000+seed);W=s.W;a=1/np.sqrt(s.D);b=1/np.sqrt(W);U=r.uniform
        return np.concatenate([U(-a,a,W*s.D),U(-a,a,W),U(-b,b,W*W+W),U(-b,b,W+1)])
    def gn(s,t,F0=None,eps=0.,z=0.,iters=200,tol=1e-10):
        """damped Gauss-Newton on 1/2|R-eps|^2+iv/2|t-z|^2 (dual solves)"""
        r,J=s.jac(t); r=r-eps; F=.5*r@r+.5*s.iv*((t-z)**2).sum(); mu=0.
        for _ in range(iters):
            g=J.T@r+s.iv*(t-z); lam=s.iv*(1+mu); st=-(g-J.T@np.linalg.solve(J@J.T+lam*np.eye(s.M),J@g))/lam; c=t+st; rc=s.res(c)-eps; Fc=.5*rc@rc+.5*s.iv*((c-z)**2).sum()
            if Fc<F:
                dF=F-Fc;t=c;F=Fc;r,J=s.jac(t);r=r-eps;mu=mu/5 if mu>1e-3 else 0.
                if dF<tol*max(F,1): break
            else:
                mu=max(mu*6,1e-2)
                if mu>1e9: break
        return t,F
    def map(s,seed):
        o=minimize(s.U,s.init(seed),jac=True,method='L-BFGS-B',options=dict(maxiter=20000,maxfun=40000,maxcor=40,ftol=1e-14,gtol=1e-8)); t,F=s.gn(o.x,iters=100,tol=1e-13); return t,F,np.abs(s.U(t)[1]).max()
    def lap(s,t):
        r,J=s.jac(t); w,Q=np.linalg.eigh(J@J.T); k=w>1e-14*w[-1]; w,Q=w[k][::-1],Q[:,k][:,::-1]; V=(Q/np.sqrt(w)).T@J; V=np.linalg.qr(V.T)[0].T*np.sign(np.sum(np.linalg.qr(V.T)[0].T*V,1))[:,None]; w=((J@V.T)**2).sum(0); dd=1/np.sqrt(w+s.iv); return dict(t=t,r=r,J=J,V=ca(V),s2=w,e=dd-s.sp)
    def draw(s,L,Z): return s.sp*Z+(Z@L['V'].T*L['e'])@L['V']
    def Sig(s,L,A,power=1): # A Sigma^power A^T
        B=A@L['V'].T; q=(L['s2']+s.iv)**-power-s.sp**(2*power); return s.sp**(2*power)*A@A.T+(B*q)@B.T
    def hmc(s,L,w0,nw,ns,thin,seed,traj=1.5,maxl=600):
        k=(1/np.sqrt(L['s2']+s.iv))<.98*s.sp; V=ca(L['V'][k]);e=ca(L['e'][k]); c=Pb.from_buffer_copy(s.c); c.r=len(e)
        out=np.empty(((ns+thin-1)//thin,s.P));st=np.empty(4); LIB[s.W].hmc(C.byref(c),d(ca(L['t'])),d(V),d(e),s.sp,d(ca(w0)),nw,ns,thin,traj,maxl,seed,d(out),d(st)); return out,st
