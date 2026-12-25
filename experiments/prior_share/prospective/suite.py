from eng2 import *
pi=np.pi; I1=lambda n:np.arange(1,n+1)/(n+1.)
G=I1(10); GX,GY=[a.ravel() for a in np.meshgrid(G,G)]; IN=np.c_[GX,GY]; b=np.linspace(0,1,10); T2=np.array([(x,y) for x in np.linspace(0,1,7) for y in np.linspace(0,1,7)]); T1=np.linspace(0,1,41); one=np.ones(10)
Uc=(1,0,0,0,0,0,0)
def poisson1(s,W=16,sp=.2):
    R=[(I1(80),(0,0,0,-1,0,0,0),1.,.05),([0.],Uc,0.,.005)]
    if np.isfinite(s): R.append(([1.],Uc,0.,s))
    return Prob(1,W,sp,R,T1)
def helm(q,W=16,sp=.2): # -u''-q pi^2 u = f, both BCs, u=x(1-x)/2; q->1 is resonance
    x=I1(80);return Prob(1,W,sp,[(x,(-q*pi**2,0,0,-1,0,0,0),1.-q*pi**2*x*(1-x)/2,.05),([0.],Uc,0.,.005),([1.],Uc,0.,.005)],T1)
def react(s): # -0.1u''+u^3=f, u=sin(pi x)
    x=I1(80);v=np.sin(pi*x);R=[(x,(0,0,0,-.1,0,1,0),.1*pi**2*v+v**3,.05),([0.],Uc,0.,.01)]
    if np.isfinite(s): R.append(([1.],Uc,0.,s))
    return Prob(1,16,.2,R,T1)
def burg(): x=I1(80);v=np.sin(pi*x);return Prob(1,16,.2,[(x,(0,0,0,-.05,0,0,1),.05*pi**2*v+pi*v*np.cos(pi*x),.05),([0.,1.],Uc,0.,.01)],T1)
def p2(s,cub=0.,W=16,sp=.3): # -Lap u + cub u^3 = f on unit square; side x=1 has noise s
    ex=lambda q:np.sin(pi*q[:,0])*np.sin(pi*q[:,1]);v=ex(IN)
    R=[(IN,(0,0,0,-1,-1,cub,0),2*pi**2*v+cub*v**3,.2),(np.c_[0*b,b],Uc,0.,.02),(np.c_[b,0*b],Uc,0.,.02),(np.c_[b,one],Uc,0.,.02)]
    if np.isfinite(s): R.append((np.c_[one,b],Uc,0.,s))
    return Prob(2,W,sp,R,T2)
def heat(mode,W=16,sp=.3): # u_t=0.2u_xx, coordinates (x,t)
    nu=.2;ex=lambda q:np.exp(-nu*pi**2*q[:,1])*np.sin(pi*q[:,0]);R=[(IN,(0,0,1,-nu,0,0,0),0.,.05),(np.c_[0*b,b],Uc,0.,.02),(np.c_[one,b],Uc,0.,.02)]
    ic=np.c_[b,0*b];ft=np.c_[b,one]
    if mode=='ic': R.append((ic,Uc,ex(ic),.02))
    if mode=='final': R.append((ft,Uc,ex(ft),.02))
    return Prob(2,W,sp,R,T2)
inf=np.inf
CF={}
for s in(.005,.02,.05,.1,.2,.5,inf): CF[f'P1|s={s}']=('A',lambda s=s:poisson1(s))
for q in(.5,.9,.98,1.): CF[f'Helm|q={q}']=('B',lambda q=q:helm(q))
for W in(8,32):
    for s in(.005,.1,inf): CF[f'P1W{W}|s={s}']=('C',lambda W=W,s=s:poisson1(s,W=W))
for sp in(.1,.4):
    for s in(.005,.1,inf): CF[f'P1sp{sp}|s={s}']=('D',lambda sp=sp,s=s:poisson1(s,sp=sp))
for s in(.02,.2,inf): CF[f'P2|s={s}']=('E',lambda s=s:p2(s))
for s in(.02,inf): CF[f'P2c|s={s}']=('F',lambda s=s:p2(s,1.))
for m in('ic','final','none'): CF[f'Heat|{m}']=('G',lambda m=m:heat(m))
for s in(.01,inf): CF[f'React|s={s}']=('H',lambda s=s:react(s))
CF['Burg']=('I',burg)
def omega(p,L):
    Ju=p.ju(L['t']);K=p.Sig(L,Ju);K2=p.iv*p.Sig(L,Ju,2);w,v=np.linalg.eigh(K);v=v[:,-1];return np.trace(K2)/np.trace(K),v@K2@v/(v@K@v),np.diag(K2)/np.maximum(np.diag(K),1e-300),K,K2
if __name__=='__main__':
    for k,(g,f) in CF.items():
        p=f();o=[]
        for j in range(2):
            a=time.time();t,F,gm=p.map(j);L=p.lap(t);om=omega(p,L);o.append((round(F,1),round((L['r']**2).mean(),3),'%.0e'%gm,round(om[0],3),round(om[1],3),'%.3g'%np.sqrt(np.trace(om[3])/len(om[3])),round(time.time()-a,1)))
        if k in('P1|s=0.005','P2|s=0.02'):
            v=np.random.default_rng(0).standard_normal(p.P);h=1e-5;fd=(p.U(t+h*v)[0]-p.U(t-h*v)[0])/(2*h);tt=p.init(3);U,g=p.U(tt);print('gradcheck',abs((p.U(tt+h*v)[0]-p.U(tt-h*v)[0])/(2*h)-g@v)/abs(g@v),'jac',np.linalg.norm((p.res(tt+h*v)-p.res(tt-h*v))/(2*h)-p.jac(tt)[1]@v)/np.linalg.norm(p.jac(tt)[1]@v)); a=time.time(); [p.U(t) for _ in range(500)]; print('us/grad',(time.time()-a)*2000)
        print(k,p.P,p.M,o,flush=True)
