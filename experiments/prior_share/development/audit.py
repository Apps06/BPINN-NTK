import numpy as np,pickle,csv
from scipy.stats import spearmanr
class Reader(pickle.Unpickler):
 def find_class(self,m,n):
    if (m,n) in [('numpy._core.multiarray','scalar'),('numpy','dtype')]:return super().find_class(m,n)
    raise ValueError(m,n)
S=Reader(open('suite.pkl','rb')).load()
R=np.array([v[1:] for v in Reader(open('regout.pkl','rb')).load()])
rho=lambda a,b:spearmanr(a,b).statistic
print('reg',len(R),rho(R[:,0],R[:,3]),rho(R[:,6],R[:,3]),R[:,1].max())
gm=lambda x:np.exp(np.mean(np.log(x)))
D=[]
for o in S:
 a=np.array([[r['om'][0],r['s']['LLA'][0],r['s']['rmap'][0],r['chi'],r['s']['LLA'][2]] for r in o['rows']])
 x,l,m,c,h=a.T
 D.append([x.mean(),l.mean(),m.mean(),np.where(x<=.05,l,m).mean(),c.mean(),h.mean(),o['R'],o['ess'],o['div'],sum(r['bad'] for r in o['rows'])])
x,l,m,g,c,h,r,e,d,b=np.array(D).T
i=np.arange(34);ok=(r<=1.1)|(i==33);clean=ok&~np.isin(i,[29,30]);strict=(r<1.01)&(e>=400)
print('div, discarded',sum(d),sum(b),'max bad',max(b),'problem',S[np.argmax(b)]['k'])
for name,a in [('included',ok),('clean',clean),('strict',strict),('test',clean&(i>=7)),('alltest',ok&(i>=7)),('strict test',strict&(i>=7)),('strict test clean',strict&clean&(i>=7)),('no Burg',clean&(i>=7)&(i<33)),('no P1/Helm',ok&(i>=23))]:
 print(name,sum(a),'rho share,chi,shift,cov,GM LLA,rmap,gate,ratio,arith LLA,gate',np.round([*[rho(y[a],l[a]) for y in (x,c)],rho(x[a],h[a]),rho(x[a],np.sqrt(np.maximum(l*l-h*h,0))[a]),*[gm(y[a]) for y in (l,m,g,g/l)],l[a].mean(),g[a].mean()],4))
print('strict',i[strict])
for j in [29,30,33]:print(S[j]['k'],D[j])
for a in ['BCDEFGHI']:
 for z in a:
    sel=clean&np.array([o['g']==z for o in S]);print(z,sum(sel),round(gm(g[sel]/l[sel]),3))
F=list(csv.DictReader(open('fits.csv')))
if len(F)==102:
 for k in ['omega','sd','contraction','effdim','rank5','rank6','rank7','errJ','errG','errK','errK2']:
    v=np.array([float(f[k]) for f in F]).reshape(34,3);y=v.mean(1)
    print(k,'rho',np.round([rho(y[a],l[a]) for a in [ok,clean,strict]],3),'max',v.max(),'min normal',v[clean].min(),'max collapsed',v[29:31].max())
    if k=='omega':print('diff',[(S[j]['k'],round(float(y[j]-x[j]),4)) for j in i if abs(y[j]-x[j])>.0001])
print('divergences',[(o['k'],int(o['div'])) for o in S])
for a in [ok,clean,strict,clean&(i>=7),ok&(i>=7)]:
 print('div',sum(d[a]),sum(d[a]>0),sum(a),'zero div rho',rho(x[a&(d==0)],l[a&(d==0)]) if sum(a&(d==0))>1 else None)
print('chain total post',sum(o['n']*(4500 if o['k'] in ['P2|s=0.02','P2c|s=0.02','P2|s=inf'] else 2000 if o['g'] in 'EFG' else 3000) for o in S))
from itertools import combinations
for name,a in [('reported',clean&(i>=7)),('incl failures',ok&(i>=7))]:
 ids=i[a]; groups=np.array([S[j]['g'] for j in ids])
 rat=np.log(g[a]/l[a]); vals=np.array([rat[groups==z].mean() for z in sorted(set(groups))])
 rand=np.random.default_rng(9)
 print(name,'family equal',np.exp(vals.mean()),'family bootstrap',np.exp(np.percentile(rand.choice(vals,(50000,len(vals))).mean(1),[2.5,97.5])))
 print('wins vs LLA',sum(g[a]<l[a]),'losses',sum(g[a]>l[a]),'vs rMAP',sum(g[a]<m[a]),sum(g[a]>m[a]))
 print('split decisions',[(S[j]['k'],[float(r['om'][0]) for r in S[j]['rows']]) for j in ids if l[j]!=g[j] and m[j]!=g[j]])
 k=sum(g[a]!=l[a]); B=np.array(list(combinations(range(len(ids)),k)))
 U=np.exp(np.log(l[a]).mean()+np.log(m[a]/l[a])[B].sum(1)/len(ids))
 print('random',k,np.percentile(U,[2.5,50,97.5]),np.mean(U<=gm(g[a])))
for o in S:
 if o['k']=='Heat|final': print([(float(r['s']['rmap'][1]),float(r['s']['rmap'][2])) for r in o['rows']])
print('zero div',i[ok&(d==0)])
with open('case_audit.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow('case share LLA rMAP gate residual mean_shift Rhat ESS divergence_flags retraction_discards'.split())
 for o,row in zip(S,D):w.writerow([o['k'],*row])
for name,a in [('reported',clean&(i>=7)),('incl failures',ok&(i>=7))]:
 rows=[r for j in i[a] for r in S[j]['rows']]
 z=np.array([r['om'][0]>.05 for r in rows]); L,M=np.array([[r['s'][q][0] for r in rows] for q in ['LLA','rmap']])
 rng=np.random.default_rng(34);res=[]
 for _ in range(100):
    choice=rng.random((500,len(z))).argsort(axis=1)<sum(z)
    res.extend(np.exp(np.log(np.where(choice,M,L).reshape(500,-1,3).mean(2)).mean(1)))
 print(name,len(rows),sum(z),np.percentile(res,[2.5,50,97.5]),np.mean(np.array(res)<=gm(g[a])))
print('mean share by case near threshold',[(S[j]['k'],x[j]) for j in i if .04<x[j]<.07])
