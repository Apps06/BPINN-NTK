import pickle,numpy as np,json; from scipy.stats import spearmanr
S=pickle.load(open('suite.pkl','rb')); col={'Heat|final','Heat|none'}
def pr(o,f): return np.mean([f(r) for r in o['rows']])
def corr(T,f=lambda r:r['om'][0]): return spearmanr([pr(o,f) for o in T],[pr(o,lambda r:r['s']['LLA'][0]) for o in T])[0]
def ci(T,f=lambda r:r['om'][0]):
    r=np.random.default_rng(0);return np.percentile([corr([T[i] for i in r.integers(0,len(T),len(T))],f) for _ in range(2000)],[2.5,97.5])
M=[o for o in S if o['R']<=1.1 or o['k']=='Burg'];N=[o for o in M if o['k'] not in col]
for n,T in(('mixed',M),('mixed non-collapsed',N),('all',S),('all non-collapsed',[o for o in S if o['k'] not in col]),('R<1.05 nc',[o for o in N if o['R']<=1.05])): print(n,len(T),'rho %.2f'%corr(T),ci(T).round(2),'chi rho %.2f'%corr(T,lambda r:r['chi']),ci(T,lambda r:r['chi']).round(2))
ms=('LLA','euclid','retr','rmap','mfvi','riem','ens','mola')
def tab(T,nm):
    lo=[o for o in T if pr(o,lambda r:r['om'][0])<=.05];hi=[o for o in T if o not in lo];print(nm,len(lo),len(hi))
    for q in ms:
        f=lambda o:np.mean([r['s'][q][0] for r in o['rows'] if q in r['s']])
        g=lambda o,i:np.mean([r['s'][q][i] for r in o['rows'] if q in r['s']])
        a,b=np.array([f(o) for o in lo]),np.array([f(o) for o in hi]);print('  %-7s lo med %.2f [%.2f,%.2f] sd %.2f | hi med %.2f [%.2f,%.2f] sd %.2f shift %.2f'%(q,np.median(a),a.min(),a.max(),np.median([g(o,1) for o in lo]),np.median(b),b.min(),b.max(),np.median([g(o,1) for o in hi]),np.median([g(o,2) for o in hi])))
tab(N,'non-collapsed mixed')
c=.05
for nm,T in(('calib',[o for o in N if o['g']=='A']),('test',[o for o in N if o['g']!='A'])):
    G={}
    for q,f in(('LLA',lambda r:r['s']['LLA'][0]),('rmap',lambda r:r['s']['rmap'][0]),('gate',lambda r:r['s']['LLA' if r['om'][0]<=c else 'rmap'][0]),('oracle',lambda r:min(r['s']['LLA'][0],r['s']['rmap'][0]))): v=np.array([pr(o,f) for o in T]);G[q]=v
    r=np.random.default_rng(1);I=r.integers(0,len(T),(4000,len(T)));gm=lambda v:np.exp(np.log(v).mean(-1))
    print(nm,len(T),{q:(round(v.mean(),3),round(float(gm(v)),3),round(v.max(),2)) for q,v in G.items()},'gate/LLA geo',np.percentile(gm(G['gate'][I])/gm(G['LLA'][I]),[2.5,50,97.5]).round(2),'gate/rmap',np.percentile(gm(G['gate'][I])/gm(G['rmap'][I]),[2.5,50,97.5]).round(2),'fits kept LLA',np.mean([r_['om'][0]<=c for o in T for r_ in o['rows']]))
R=[r for o in N for r in o['rows']];o1=np.array([r['om'][1] for r in R]);sh=np.array([r['sh'] for r in R]);vr=np.array([r['vr'] for r in R])
print('low share vr range',vr[o1<=.05].min(),vr[o1<=.05].max(),'high',vr[o1>.2].min(),vr[o1>.2].max(),'shift low max',sh[o1<=.05].max(),'gamma med/max',np.median((sh/np.sqrt(o1))[o1>.05]),np.max((sh/np.sqrt(o1))[o1>.05]),'over',np.mean(vr[o1>.2]<1))
