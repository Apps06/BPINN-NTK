"""Candidate theorem: W2(N(m,K_pi), LLA)/sqrt(tr K_LLA) <= Gam*sqrt(share), Gam^2 = E_pi|Q^{-1/2} grad e|^2.
Quadrature on 2D posteriors pi ~ exp(-(x)'L(x)/2 + e(x)), L=A'A+Q, grad e(0)=0. Includes strongly non-log-concave and bimodal e."""
import numpy as np
rng=np.random.default_rng(5)
def psd(A): w,v=np.linalg.eigh((A+A.T)/2);return (v*np.sqrt(np.maximum(w,0)))@v.T
DR=[];SH=[];DD=[];bad=0;R=[];nlc=0;bi=0
for T in range(300):
    q=np.exp(rng.uniform(-1,1,2));O=np.linalg.qr(rng.standard_normal((2,2)))[0];Q=O@np.diag(q)@O.T
    s=np.exp(rng.uniform(-3,4,2));O=np.linalg.qr(rng.standard_normal((2,2)))[0];L=O@np.diag(s)@O.T+Q;B=rng.standard_normal((3,2))
    n=5;C=rng.uniform(-3,3,(n,2));a=rng.uniform(-6,6,n)*rng.choice([.1,.5,1]);h=np.exp(rng.uniform(-.7,1,n))
    g=np.linspace(-9,9,361);X=np.stack(np.meshgrid(g,g,indexing='ij'),-1).reshape(-1,2)
    def e_g(X):
        d=X[:,None]-C;k=a*np.exp(-.5*(d**2).sum(-1)/h**2);return k.sum(1),-(d*(k/h**2)[...,None]).sum(1)
    e,ge=e_g(X);g0=e_g(np.zeros((1,2)))[1][0];e=e-X@g0;ge=ge-g0      # stationary at 0, like the MAP
    lp=-.5*np.einsum('ij,jk,ik->i',X,L,X)+e;p=np.exp(lp-lp.max());p/=p.sum()
    M=p.reshape(361,361)
    if max(M[0].sum(),M[-1].sum(),M[:,0].sum(),M[:,-1].sum())>1e-9: continue
    if 1/np.sqrt(np.linalg.eigvalsh(L)[-1])<.12: continue      # grid resolves the density
    m=p@X;S=(X-m).T@((X-m)*p[:,None]);K0=B@S@B.T;K=B@np.linalg.inv(L)@B.T;hh=psd(K0)
    W=np.sqrt(max((np.square(B@m)).sum()+np.trace(K)+np.trace(K0)-2*np.trace(psd(hh@K@hh)),0))/np.sqrt(np.trace(K))
    Li=np.linalg.inv(L);om=np.trace(B@Li@Q@Li@B.T)/np.trace(K);G=np.sqrt(p@np.einsum('ij,jk,ik->i',ge,np.linalg.inv(Q),ge))
    r=W/(G*np.sqrt(om));R.append(r);bad+=r>1+1e-6
    for w in rng.standard_normal((5,3)):
        b=B.T@w;v0=b@S@b;v=b@Li@b;o=b@Li@Q@Li@b/v;d=np.sqrt((b@m)**2+(np.sqrt(v0)-np.sqrt(v))**2)/np.sqrt(v);DR.append(d/(G*np.sqrt(o)));SH.append(abs(np.sqrt(v0/v)-1)/(G*np.sqrt(o)))
    x=G*np.sqrt(om)
    if x<1: DD.append((W*np.sqrt(np.trace(K)/np.trace(K0)))/(x/(1-x)))
    P=M;loc=(P[1:-1,1:-1]>P[:-2,1:-1])&(P[1:-1,1:-1]>P[2:,1:-1])&(P[1:-1,1:-1]>P[1:-1,:-2])&(P[1:-1,1:-1]>P[1:-1,2:])&(P[1:-1,1:-1]>1e-3*P.max());bi+=loc.sum()>1


print('cases',len(R),'multimodal',bi,'joint max',max(R),'| directional n',len(DR),'max',max(DR),'sd part max',max(SH),'| D bound n',len(DD),'max ratio',max(DD))
