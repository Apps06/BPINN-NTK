import pickle,glob,os,numpy as np; from suite import CF; from lib2 import rank_rhat,ess; from scipy.linalg import sqrtm
def fn(t,k,j): return f"sv/{t}_{k.replace('|','_')}_{j}.pkl"
def ld(t,k): return [pickle.load(open(f,'rb')) for j in range(10) for f in[fn(t,k,j)] if os.path.exists(f)]
def psd(A): w,v=np.linalg.eigh((A+A.T)/2); return (v*np.sqrt(np.maximum(w,0)))@v.T
def w2(m,K,m0,K0): h=psd(K0); return np.sqrt(max(((m-m0)**2).sum()+np.trace(K)+np.trace(K0)-2*np.trace(psd(h@K@h)),0)/np.trace(K0))
def analyse(k):
    C=ld('c',k);A=ld('a',k)
    if len(C)<4: return None
    F=np.stack([c['F'] for c in C]);X=F.reshape(-1,F.shape[2]);sd=X.std(0);act=np.where(sd>.05*sd.max())[0][::max(1,len(sd)//15)]
    R=max(rank_rhat(F[:,:,i]) for i in act);E=min(ess(F[:,:,i]) for i in act)
    o=dict(k=k,g=CF[k][0],R=R,ess=E,div=sum(c['st'][2] for c in C),n=len(C),rows=[])
    mult=R>1.1;cm=F.mean(1)
    for a in A:
        # per-branch reference when chains disagree: chains whose mean is closest in cluster to this MAP
        if mult and k=='Burg':
            d0=np.array([np.abs(c-a['u']).max() for c in cm]);use=d0<(d0.min()+d0.max())/2;Y=F[use].reshape(-1,X.shape[1])
        else: Y=X
        m0,K0=Y.mean(0),np.cov(Y.T);s={};M={'LLA':(a['u'],a['K'])}
        for q in('euclid','retr','rmap','mfvi','riem'):
            if q in a and len(a[q])>10: M[q]=(a[q].mean(0),np.cov(a[q].T))
        if 'ens' in a:
            e=a['ens'];M['ens']=(e.mean(0),np.cov(e.T));M['mola']=(e.mean(0),a['ensK'].mean(0)+np.cov(e.T,bias=True))
        for q,(m,K) in M.items(): s[q]=(w2(m,K,m0,K0),np.sqrt(np.trace(K)/np.trace(K0)),np.sqrt(((m-m0)**2).sum()/np.trace(K0)))
        w,v=np.linalg.eigh(a['K']);v=v[:,-1];kv=v@a['K']@v
        o['rows'].append(dict(s=s,om=a['om'],vr=v@K0@v/kv,sh=abs(v@(m0-a['u']))/np.sqrt(kv),tn=a['tn'],chi=a['chi'],bad=a['bad'],tm=a['tm']))
    rng=np.random.default_rng(0);o['floor']=np.mean([w2(X[i].mean(0),np.cov(X[i].T),X.mean(0),np.cov(X.T)) for i in(rng.choice(len(X),400) for _ in range(20))])
    return o
if __name__=='__main__':
    out=[]
    for k in CF:
        o=analyse(k)
        if o is None: continue
        out.append(o);r=o['rows'];av=lambda q,i=0:np.mean([z['s'][q][i] for z in r if q in z['s']])
        print('%-14s R%.3f ess%5.0f div%3d om %s vr %s sh %s | W2 '%(k,o['R'],o['ess'],o['div'],np.round([z['om'][1] for z in r],3),np.round([z['vr'] for z in r],2),np.round([z['sh'] for z in r],2)),{q:round(float(av(q)),2) for q in('LLA','euclid','retr','rmap','mfvi','riem','ens','mola')},'fl%.2f'%o['floor'])
    pickle.dump(out,open('suite.pkl','wb'))
