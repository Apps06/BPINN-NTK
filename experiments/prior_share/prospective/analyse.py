# written before the reference chains finished; follows PROTOCOL.md
from run import *; from lib2 import rank_rhat,srhat; from scipy.linalg import sqrtm; from scipy.stats import norm,rankdata,spearmanr; import json
def ess(c):
    from lib2 import ess as e; z=norm.ppf((rankdata(c).reshape(c.shape)-.375)/(c.size+.25)); return e(z)
def psd(A): w,v=np.linalg.eigh((A+A.T)/2);return (v*np.sqrt(np.maximum(w,0)))@v.T
def w2(m,K,m0,K0): h=psd(K0);return np.sqrt(max(((m-m0)**2).sum()+np.trace(K)+np.trace(K0)-2*np.trace(psd(h@K@h)),0)/np.trace(K0))
ld=lambda t,k,n:[pickle.load(open(fn(t,k,j),'rb')) for j in range(n) if os.path.exists(fn(t,k,j))]
def case(k):
    C=ld('c',k,4);A=ld('a',k,3)
    if len(C)<4 or len(A)<3: return None
    F=np.stack([c['F'] for c in C]);X=F.reshape(-1,F.shape[2]);m0=X.mean(0);K0=np.cov(X.T);w,v=np.linalg.eigh(K0)
    Q=[F[:,:,i] for i in range(F.shape[2])]+[((F-m0)@v[:,-i])**2 for i in(1,2,3)]
    # Monte Carlo error of D: two halves of chains compared
    a,b_=[F[q].reshape(-1,X.shape[1]) for q in([0,1],[2,3])]
    o=dict(k=k,R=max(map(rank_rhat,Q)),ess=min(map(ess,Q)),div=float(sum(c['st'][2] for c in C)/16000),floor=float(w2(a.mean(0),np.cov(a.T),b_.mean(0),np.cov(b_.T))),mapU=[c['mapU'] for c in C],
      om=float(np.mean([z['om'] for z in A])))
    g=[]
    for z in A:
        l=w2(z['u'],z['K'],m0,K0);r=w2(z['rmap'].mean(0),np.cov(z['rmap'].T),m0,K0);e=w2(z['eu'].mean(0),np.cov(z['eu'].T),m0,K0);g.append((l,r,l if z['om']<=.05 else r,e,np.sqrt(np.trace(z['K'])/np.trace(K0))))
    o.update(zip(('LLA','rMAP','gate','Eucl','sdr'),map(float,np.mean(g,0))));return o
if __name__=='__main__':
    P=json.load(open('predictions.json'))['pred'];out=[]
    for k in list(N)+REP:
        o=case(k)
        if o is None: print(k,'incomplete');continue
        if k in P:
            for q in('sd','con','ed','chi'): o[q]=float(np.mean([z[q] for z in P[k]]))
            o['rank']=min(z['rank'] for z in P[k]);o['flag']=o['rank']<.70
        o['prim']=bool(o['R']<1.01 and o['ess']>=400 and o['div']<.001);o['sec']=bool(o['R']<1.05 and o['ess']>=100 and o['div']<.001);out.append(o)
        print('%-16s om%7.4f flag %-5s R%6.3f ess%6.0f div%.4f floor%.2f | LLA%6.2f rMAP%6.2f gate%6.2f Eucl%7.1f sdr%5.2f %s'%(k,o['om'],o.get('flag'),o['R'],o['ess'],o['div'],o['floor'],o['LLA'],o['rMAP'],o['gate'],o['Eucl'],o['sdr'],'PRIMARY' if o['prim'] else 'secondary' if o['sec'] else 'unusable'))
    json.dump(out,open('results.json','w'),indent=1);new=[o for o in out if o['k'] in P];r=np.random.default_rng(0)
    for nm,S_ in(('primary',[o for o in new if o['prim']]),('secondary',[o for o in new if o['sec']]),('all',new)):
        for fl,L in(('unflagged',[o for o in S_ if not o['flag']]),('incl flagged',S_)):
            if len(L)<4: print(nm,fl,len(L));continue
            y=[o['LLA'] for o in L];s=lambda q,sg=1:round(sg*spearmanr([o[q] for o in L],y)[0],3);x=np.array([o['om'] for o in L]);Y=np.array(y)
            B=[spearmanr(x[i],Y[i])[0] for i in(r.integers(0,len(L),len(L)) for _ in range(4000))];gm=lambda q:np.exp(np.mean(np.log([o[q] for o in L])))
            print(nm,fl,'n',len(L),'share',s('om'),np.round(np.nanpercentile(B,[2.5,97.5]),2),'sd',s('sd'),'contraction',s('con'),'-effdim',s('ed',-1),'resid',s('chi'),'| GM LLA %.3f rMAP %.3f gate %.3f | arith %.2f %.2f %.2f'%(gm('LLA'),gm('rMAP'),gm('gate'),*[np.mean([o[q] for o in L]) for q in('LLA','rMAP','gate')]))
    print('H4 violations',[ (o['k'],round(o['om'],4),round(o['LLA'],2)) for o in new if not o['flag'] and o['om']<=.05 and o['LLA']>.5])
