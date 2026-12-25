import ctypes as C, numpy as np, os
from scipy.optimize import minimize
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
lib=C.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),'libeng.so'))
dp=C.POINTER(C.c_double)
class Prob(C.Structure):
    _fields_=[(n,C.c_int) for n in('kind','ni','nb','no','inv')]+[(n,C.c_double) for n in('nu','sp','sb','sy','sprior','eta0','eta_sd')]+[(n,dp) for n in('xi','f','xb','xo','yo')]
def d(a): return a.ctypes.data_as(dp)
lib.energy.restype=C.c_double; lib.retract.restype=C.c_double
lib.hmc.argtypes=[C.POINTER(Prob),dp,dp,dp,C.c_int,C.c_int,C.c_int,C.c_double,C.c_int,C.c_uint64,dp,dp]
lib.retract.argtypes=[C.POINTER(Prob),dp,dp,dp,dp,C.c_int,C.c_int,C.c_double,dp,C.POINTER(C.c_int)]
XT=np.linspace(0,1,41)
class P:
    def __init__(s,setting,noise=0,n_int=80,sprior=.2):
        s.name=setting; k=dict(kind=0,nu=.05,sp=.05,sb=.005,sy=.01,sprior=sprior,eta0=np.log(.08),eta_sd=.5,inv=0)
        s.xi=np.arange(1,n_int+1)/(n_int+1.); s.xb=np.array([0.,1.]); s.xo=np.zeros(0); s.yo=np.zeros(0)
        q=lambda x:.5*x*(1-x); s.exact=q; s.f=np.ones(n_int)
        if setting=='poisson': s.xo=np.linspace(.05,.95,10); s.yo=q(s.xo)+.01*np.random.default_rng(noise).standard_normal(10)
        elif setting=='illposed': s.xb=np.array([0.]); s.xo=np.linspace(.05,.45,8); s.yo=q(s.xo)+.01*np.random.default_rng(noise).standard_normal(8)
        elif setting=='underdet': s.xb=np.array([0.])
        elif setting=='poisson0': pass
        elif setting in('burgers','inverse_burgers'):
            k.update(kind=1,sb=.01); s.exact=lambda x:np.sin(np.pi*x)
            s.f=.05*np.pi**2*np.sin(np.pi*s.xi)+np.pi*np.sin(np.pi*s.xi)*np.cos(np.pi*s.xi)
            if setting=='inverse_burgers':
                k.update(inv=1,sy=.02); s.xo=np.linspace(.05,.95,15); s.yo=np.sin(np.pi*s.xo)+.02*np.random.default_rng(noise+500).standard_normal(15)
        s.k=k; s.c=Prob(ni=n_int,nb=len(s.xb),no=len(s.xo),xi=d(s.xi),f=d(s.f),xb=d(s.xb),xo=d(s.xo),yo=d(s.yo),**k)
        s.dim=321+k['inv']; s.M=n_int+len(s.xb)+len(s.xo)
        s.iv=np.full(s.dim,1/sprior**2); s.mu=np.zeros(s.dim)
        if k['inv']: s.iv[-1]=1/.25; s.mu[-1]=k['eta0']
    def U(s,t):
        g=np.empty(s.dim); return lib.energy(C.byref(s.c),d(np.ascontiguousarray(t)),d(g)),g
    def res(s,t):
        r=np.empty(s.M); lib.residual(C.byref(s.c),d(np.ascontiguousarray(t)),d(r)); return r
    def jac(s,t):
        r=np.empty(s.M);J=np.empty((s.M,s.dim)); lib.jac(C.byref(s.c),d(np.ascontiguousarray(t)),d(r),d(J)); return r,J
    def u(s,t,x=XT):
        o=np.empty(len(x)); lib.field(d(np.ascontiguousarray(t)),d(x),len(x),d(o)); return o
    def ju(s,t,x=XT,order=0):
        J=np.empty((len(x),s.dim)); lib.field_jac(d(np.ascontiguousarray(t)),d(x),len(x),order,s.dim,d(J)); return J
    def init(s,seed):
        # PyTorch default Linear init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for weights and biases
        r=np.random.default_rng(10_000+seed); t=np.concatenate([r.uniform(-1,1,16),r.uniform(-1,1,16),r.uniform(-.25,.25,256),r.uniform(-.25,.25,16),r.uniform(-.25,.25,17)])
        return np.append(t,s.k['eta0']) if s.k['inv'] else t
    def map(s,seed,maxiter=20000,gn=60):
        t=s.init(seed); o=minimize(s.U,t,jac=True,method='L-BFGS-B',options=dict(maxiter=maxiter,maxfun=60000,maxcor=50,ftol=1e-15,gtol=1e-9)); t=o.x
        # damped Gauss-Newton polish
        U,g=s.U(t); mu=1e-3
        for _ in range(gn):
            _,J=s.jac(t); st=np.linalg.solve(J.T@J+np.diag(s.iv)*(1+mu),-g); n,gn_=s.U(t+st)
            if n<U: t=t+st; U,g=n,gn_; mu=max(mu/5,1e-8)
            else: mu*=10
            if np.abs(g).max()<1e-8 or mu>1e6: break
        return t,U,np.abs(g).max()
    def lap(s,t):
        r,J=s.jac(t); Sig=np.linalg.inv(J.T@J+np.diag(s.iv)); Sig=.5*(Sig+Sig.T); return r,J,Sig,np.linalg.cholesky(Sig)
    def hmc(s,t0,L,w0,nw,ns,thin,seed,traj=1.5,maxl=400):
        out=np.empty(((ns+thin-1)//thin,s.dim)); st=np.empty(3); lib.hmc(C.byref(s.c),d(t0),d(np.ascontiguousarray(L)),d(w0),nw,ns,thin,traj,maxl,seed,d(out),d(st)); return out,st
    def retract(s,t0,r0,jd,de,mode,iters,tol):
        o=np.empty(s.dim); n=C.c_int(0); q=lib.retract(C.byref(s.c),d(t0),d(r0),d(jd),d(de),mode,iters,tol,d(o),C.byref(n)); return o,q,n.value
