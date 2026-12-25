from suite import *; from scipy.integrate import solve_ivp
def rmap(p,L,n,rng): return np.array([p.gn(L['t'],eps=rng.standard_normal(p.M),z=p.sp*rng.standard_normal(p.P),iters=60,tol=1e-6)[0] for _ in range(n)])
def retr(p,L,D,iters=60):
    out=[];bad=0
    for x in D:   # single-jump damped Gauss-Newton onto R(th)=R*+J delta
        tg=L['r']+L['J']@x;t=L['t']+x;r=p.res(t)-tg;F=r@r;mu=1e-6
        for _ in range(iters):
            if F/p.M<1e-4: break
            _,J=p.jac(t);G=J@J.T;c=t-J.T@np.linalg.solve(G+mu*np.trace(G)/p.M*np.eye(p.M),r);rc=p.res(c)-tg;Fc=rc@rc
            if Fc<F: t,r,F=c,rc,Fc;mu=max(mu/10,1e-12)
            else: mu*=30
        if F/p.M>.25: bad+=1;continue
        out.append(t)
    return np.array(out),bad
def mfvi(p,t0,rng,n=30000):
    m=t0.copy();s=np.full(p.P,-5.);M=np.zeros((2,p.P));V=np.zeros((2,p.P));am=0;As=0;k0=int(.7*n)
    for k in range(1,n+1):
        e=rng.standard_normal(p.P);sd=np.exp(s);_,g=p.U(m+sd*e);G=np.array([g,g*e*sd-1.]);M=.9*M+.1*G;V=.999*V+.001*G*G;lr=3e-3*(1-k/n)+1e-5;st=lr*(M/(1-.9**k))/(np.sqrt(V/(1-.999**k))+1e-8);m-=st[0];s-=st[1]
        if k>k0: am=am+m;As=As+s
    return am/(n-k0),np.exp(As/(n-k0))
def riem(p,L,D,tmax=6.):
    out=[];fail=0
    P=p.P
    for v in D:
        a=time.time()
        def f(_,y):
            if time.time()-a>tmax: raise TimeoutError
            x,q=y[:P],y[P:];g=p.U(x)[1];nq=np.linalg.norm(q)+1e-300;h=1e-5/nq;H=(p.U(x+h*q)[1]-p.U(x-h*q)[1])/(2*h);return np.r_[q,-g*(q@H)/(1+g@g)]
        try: y=solve_ivp(f,(0,1),np.r_[L['t'],v],rtol=1e-4,atol=1e-4,method='RK45').y[:P,-1];out.append(y)
        except TimeoutError: fail+=1
    return np.array(out),fail
if __name__=='__main__':
    for k in('P1|s=0.005','P1|s=inf','P2|s=0.02','P1W32|s=inf'):
        p=CF[k][1]();t,F,_=p.map(0);L=p.lap(t);rng=np.random.default_rng(0);a=time.time();[p.U(t) for _ in range(1000)];print(k,'us',(time.time()-a)*1e3)
        D=p.draw(L,rng.standard_normal((20,p.P)));K=p.Sig(L,p.ju(t));sl=np.sqrt(np.trace(K))
        for nm,fn in(('rmap',lambda:rmap(p,L,20,rng)),('retr',lambda:retr(p,L,D)[0]),('riem',lambda:riem(p,L,D[:6])[0])):
            a=time.time();T=fn();n=max(len(T),1);print('  ',nm,'s/draw',(time.time()-a)/20,'n',len(T),'sd/lla',np.sqrt(np.var([p.u(x) for x in T],0).sum())/sl if len(T)>1 else None)
        a=time.time();m,s=mfvi(p,t,rng);print('   mfvi',time.time()-a,'sd/lla',np.sqrt(np.var([p.u(m+s*rng.standard_normal(p.P)) for _ in range(200)],0).sum())/sl)
        a=time.time();o,st=p.hmc(L,rng.standard_normal(p.P),300,100,1,1);print('   hmc ms/it',(time.time()-a)/400*1e3,st)
    for q in(.5,.9,.98,1.):
        p=CF[f'Helm|q={q}'][1]();t,F,g=p.map(0);L=p.lap(t);print(q,F,(L['r']**2).mean(),omega(p,L)[:2])
