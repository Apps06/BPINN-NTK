from meth import *
def pts(x,c,y,s): # per-point coefficients: c is (n,7)
    y=np.broadcast_to(y,(len(x),)); return [(np.atleast_1d(x[i]) if np.ndim(x[i])==0 else x[i:i+1],c[i],float(y[i]),s) for i in range(len(x))]
X=I1(80);O=np.zeros(80)
def co(n=80,**k):
    c=np.zeros((n,7))
    for q,v in k.items(): c[:,dict(u=0,x=1,y=2,xx=3,yy=4,c=5,b=6)[q]]=v
    return c
def P1(rows,noise=None,**k):
    if noise is not None:
        r=np.random.default_rng(noise); rows=[(x,c,np.broadcast_to(y,(len(np.atleast_1d(x)),))+s*r.standard_normal(len(np.atleast_1d(x))),s) for x,c,y,s in rows]
    return Prob(1,16,.2,rows,T1)
def bc(x,v,s): return ([x],Uc,v,s)
def darcy(r,noise=None): # -(a u')'=f, a=1+.8 sin 2 pi x, u=sin(pi x)/2
    a=1+.8*np.sin(2*pi*X);da=1.6*pi*np.cos(2*pi*X);f=-(da*.5*pi*np.cos(pi*X)-a*.5*pi**2*np.sin(pi*X))
    return P1(pts(X,co(xx=-a,x=-da),f,.05)+[bc(0.,0.,.005)]+([bc(1.,0.,r)] if np.isfinite(r) else []),noise)
def advd(l,r,noise=None): # -.1u''+u'=1 , u(0)=u(1)=0 (boundary layer at x=1)
    return P1([(X,(0,1.,0,-.1,0,0,0),1.,.05)]+([bc(0.,0.,l)] if np.isfinite(l) else [])+([bc(1.,0.,r)] if np.isfinite(r) else []),noise)
def ac(r): # Allen-Cahn -.05u''+u^3-u=f, u=.8 sin(pi x)
    v=.8*np.sin(pi*X);return P1([(X,(-1.,0,0,-.05,0,1.,0),.05*pi**2*v+v**3-v,.05),bc(0.,0.,.01)]+([bc(1.,0.,r)] if np.isfinite(r) else []))
def scr(r): # screened -u''+25u=1
    return P1([(X,(25.,0,0,-1.,0,0,0),1.,.05),bc(0.,0.,.005)]+([bc(1.,0.,r)] if np.isfinite(r) else []))
def gap(w): # -u''=1 but physics unobserved in a central gap of width w
    k=np.abs(X-.5)>=w/2;return P1([(X[k],(0,0,0,-1.,0,0,0),1.,.05),bc(0.,0.,.005),bc(1.,0.,.005)])
def P2(rows): return Prob(2,16,.3,rows,T2)
S=lambda q:np.sin(pi*q[:,0])*np.sin(pi*q[:,1])
def ad2(out): # -.2 Lap u + u_x = f, u=sin sin ; side x=1 is outflow
    f=.4*pi**2*S(IN)+pi*np.cos(pi*IN[:,0])*np.sin(pi*IN[:,1])
    return P2([(IN,(0,1.,0,-.2,-.2,0,0),f,.05)]+[(e,Uc,0.,.02) for e in(np.c_[0*b,b],np.c_[b,0*b],np.c_[b,one])]+([(np.c_[one,b],Uc,0.,.02)] if out else []))
def dar2(full): # -div(a grad u)=f, a=1+.5x
    x,y=IN.T;a=1+.5*x;f=2*pi**2*a*S(IN)-.5*pi*np.cos(pi*x)*np.sin(pi*y)
    return P2(pts(IN,co(100,xx=-a,yy=-a,x=-.5),f,.2)+[(e,Uc,0.,.02) for e in(np.c_[0*b,b],np.c_[b,0*b],np.c_[b,one])]+([(np.c_[one,b],Uc,0.,.02)] if full else []))
def wave(m): # u_tt=.25u_xx, u=sin(pi x)cos(pi t/2)
    R=[(IN,(0,0,0,-.25,1.,0,0),0.,.05),(np.c_[0*b,b],Uc,0.,.02),(np.c_[one,b],Uc,0.,.02)];v=np.sin(pi*b);ic=np.c_[b,0*b]
    if m!='none': R.append((ic,Uc,v,.02))
    if m=='full': R.append((ic,(0,0,1.,0,0,0,0),0.,.02))
    return P2(R)
N={}
for n,r in(('full',.005),('loose',.1),('free',inf)): N['Darcy|'+n]=lambda r=r:darcy(r)
N['Darcy|noisy']=lambda:darcy(.005,1)
N['AdvDiff|full']=lambda:advd(.005,.005)
N['AdvDiff|no_out']=lambda:advd(.005,inf)
N['AdvDiff|no_in']=lambda:advd(inf,.005)
N['AdvDiff|noisy']=lambda:advd(.005,.005,2)
N['AllenCahn|full']=lambda:ac(.01)
N['AllenCahn|free']=lambda:ac(inf)
N['Screened|full']=lambda:scr(.005)
N['Screened|free']=lambda:scr(inf)
for w in(.2,.4,.7): N[f'Gap|{w}']=lambda w=w:gap(w)
N['AdvDiff2|full']=lambda:ad2(1);N['AdvDiff2|no_out']=lambda:ad2(0)
N['Darcy2|full']=lambda:dar2(1);N['Darcy2|free']=lambda:dar2(0)
for m in('full','no_vel','none'): N['Wave|'+m]=lambda m=m:wave(m)
def rk(p,t): a=np.linalg.svd(np.r_[p.jac(t)[1],p.ju(t)],compute_uv=False);return (a>a[0]*1e-6).sum()
def pred(k):
    p=N[k]();o=[]
    for j in range(3):
        t,F,g=p.map(j);L=p.lap(t);om,_,_,K,_=omega(p,L);U=p.ju(t);r=np.random.default_rng(j)
        q=rk(p,t)/np.mean([rk(p,t+.1*p.sp*r.standard_normal(p.P)) for _ in range(5)])
        o.append(dict(om=float(om),rank=float(q),sd=float(np.sqrt(np.trace(K)/len(K))),con=float(np.trace(K)/np.sum(U**2)*p.iv),ed=float((L['s2']/(L['s2']+p.iv)).sum()),chi=float((L['r']**2).mean()),F=float(F),g=float(g)))
    return k,o
