exec(open('an6.py').read().split("open('../tabA")[0].replace("print(","(lambda *a,**k:None)("))
print('unmixed',[(o['k'],round(pr(o,lambda r:r['om'][0]),3)) for o in S if o not in M])
gm=lambda v:np.exp(np.mean(np.log(v)))
A=[o for o in N if o['g']=='A'];T=[o for o in N if o['g']!='A']
for c in(.005,.01,.02,.03,.04,.05,.06,.1,.2,.3): print(c,*[round(gm([pr(o,lambda r:r['s']['LLA' if r['om'][0]<=c else 'rmap'][0]) for o in X]),3) for X in(A,T)])
fam={}
for o in T: fam.setdefault(o['g'],[]).append(o)
for g,X in fam.items(): print(g,len(X),*[(q,round(gm([pr(o,f) for o in X]),3)) for q,f in(('LLA',lambda r:r['s']['LLA'][0]),('rmap',lambda r:r['s']['rmap'][0]),('gate',lambda r:r['s']['LLA' if r['om'][0]<=.05 else 'rmap'][0]))])
print('shift max o1>.2',sh[o1>.2].max(),'max',sh.max())
import glob
def W2(m,K,m0,K0):
    w,v=np.linalg.eigh(K0);h=(v*np.sqrt(np.maximum(w,0)))@v.T;return np.sqrt(max(0,((m-m0)**2).sum()+np.trace(K+K0)-2*np.sqrt(np.maximum(np.linalg.eigvalsh(h@K@h),0)).sum())/np.trace(K0))
r=np.random.default_rng(0);tt=[]
for o in N:
    F=np.concatenate([pickle.load(open(f,'rb'))['F'] for f in sorted(glob.glob('sv/c_'+o['k'].replace('|','_')+'_?.pkl'))]) if o['k']!='Burg' else None
    if F is None: continue
    i=r.permutation(len(F))[:400];x=F[i];tt.append(W2(x.mean(0),np.cov(x.T),F.mean(0),np.cov(F.T)))
print('floor',np.round([np.min(tt),np.median(tt),np.max(tt)],3))
tot=sum(pickle.load(open(f,'rb'))['time'] for f in glob.glob('sv/c_*.pkl'));t2=sum(sum(pickle.load(open(f,'rb'))['tm'].values()) for f in glob.glob('sv/a_*.pkl'));print('core h',tot/3600,t2/3600)
tm=[pickle.load(open(f,'rb'))['time'] for f in glob.glob('sv/c_*.pkl')];print('chain s',np.percentile(tm,[0,50,100]))
# numeric check of theorem in r=2 by quadrature
bad=0;tight=0;g=np.linspace(-1,1,401)
for it in range(400):
    B=r.standard_normal((2,2));Q=B@B.T+.1*np.eye(2);a=r.standard_normal((1,2))*10**r.uniform(-1,1.5);Lam=a.T@a+Q;be=r.uniform(.05,.9)
    LQ=np.linalg.cholesky(Q) # e = sum be*(-+)(cos) in Q-coords z=LQ^T rho ; hess bounded by be
    k=r.uniform(.3,2,2);ph=r.uniform(0,6.28,2);C=np.linalg.inv(Lam);S_=np.linalg.cholesky(C);X,Y=np.meshgrid(g*12,g*12);Z=np.c_[X.ravel(),Y.ravel()];rho=Z@S_.T;z=rho@LQ
    e=sum(be/k[i]**2*(np.cos(k[i]*z[:,i]+ph[i])) for i in(0,1));Ga=np.sqrt(sum((be/k[i])**2 for i in(0,1)))
    lp=-.5*(Z**2).sum(1)+e;p=np.exp(lp-lp.max());p/=p.sum();w=r.standard_normal(2);f=rho@w;m=p@f;v=p@(f-m)**2;vl=w@C@w;om=(w@C@Q@C@w)/vl;R_=v/vl
    ok=R_>=1/(1+be*om)-1e-6 and R_<=1+be/(1-be)*om+1e-6 and abs(m)/np.sqrt(vl)<=Ga*np.sqrt(om)+1e-6;bad+=not ok
print('theorem violations',bad,'of 400')
