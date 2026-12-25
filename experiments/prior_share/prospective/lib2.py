import numpy as np
from scipy.stats import norm, rankdata
def srhat(c):
    n=c.shape[1]//2; s=np.concatenate([c[:,:n],c[:,-n:]]); W=s.var(1,ddof=1).mean(); B=n*s.mean(1).var(ddof=1); return np.sqrt(((n-1)/n*W+B/n)/W)
def rank_rhat(c):
    z=norm.ppf((rankdata(c).reshape(c.shape)-.375)/(c.size+.25)); f=np.abs(c-np.median(c)); zf=norm.ppf((rankdata(f).reshape(c.shape)-.375)/(c.size+.25)); return max(srhat(z),srhat(zf))
def ess(c):
    m,n=c.shape; h=n//2; s=np.concatenate([c[:,:h],c[:,-h:]]); m,n=s.shape
    x=s-s.mean(1,keepdims=True); F=np.fft.rfft(x,2*n); ac=np.fft.irfft(F*F.conj())[:,:n]/n; W=(ac[:,0]*n/(n-1)).mean(); vp=W*(n-1)/n+s.mean(1).var(ddof=1)
    rho=1-(W-ac.mean(0)*n/(n-1))/vp; T=0; prev=1e9
    for k in range(0,n-1,2):
        q=rho[k]+rho[k+1]
        if q<0: break
        q=min(q,prev); prev=q; T+=2*q
    return m*n/max(T-1,1e-9)
def relF(a,b): return np.linalg.norm(a-b)/np.linalg.norm(b)
def rmap(p,t0,r0,J0,S0,rng,iters=40):
    """Randomised-MAP / rPINN draw: argmin 1/2|R(th)-eps|^2+1/2|th-zeta|^2_prior, damped Gauss-Newton from the MAP."""
    eps=rng.standard_normal(p.M); z=p.mu+rng.standard_normal(p.dim)/np.sqrt(p.iv); t=t0.copy(); r,J=p.jac(t); r=r-eps; F=.5*r@r+.5*(p.iv*(t-z)**2).sum(); mu=0.; sp=1/p.iv; g=J.T@r+p.iv*(t-z)
    for _ in range(iters):
        d_=sp/(1+mu); A=(J*d_)@J.T+np.eye(p.M); y=d_*g; st=-(y-d_*(J.T@np.linalg.solve(A,J@y))); c=t+st; rc=p.res(c)-eps; Fc=.5*rc@rc+.5*(p.iv*(c-z)**2).sum()
        if Fc<F:
            dF=F-Fc; t=c; F=Fc; r,J=p.jac(t); r=r-eps; g=J.T@r+p.iv*(t-z); mu=mu/5 if mu>1e-3 else 0.
            if dF<1e-5*max(F,1): break
        else: mu=max(mu*6,1e-2)
        if mu>1e8: break
    return t
