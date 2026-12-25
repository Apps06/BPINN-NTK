import pickle,numpy as np; from an4 import *; from scipy.stats import spearmanr; from reg import RG
out=[];px=[];py=[]
for k in RG:
    A=[pickle.load(open('sv/r_%s_%s_%s_%d.pkl'%(*k,j),'rb')) for j in range(4)];F=np.stack([a['F'] for a in A]);X=F.reshape(-1,41);R=max(rank_rhat(F[:,:,i]) for i in range(0,41,3));E=min(ess(F[:,:,i]) for i in range(0,41,3))
    m0,K0=X.mean(0),np.cov(X.T);D=np.mean([w2(a['u'],a['K'],m0,K0) for a in A[:3]]);G=np.mean([w2(a['rmap'].mean(0),np.cov(a['rmap'].T),m0,K0) for a in A[:3]]);om=np.mean([a['om'][0] for a in A[:3]])
    # pointwise W2 / posterior sd
    pw=np.mean([np.hypot(a['u']-m0,np.sqrt(np.diag(a['K']))-X.std(0))/X.std(0) for a in A[:3]],0);ox=np.mean([a['omx'] for a in A[:3]],0);rho=spearmanr(ox,pw)[0]
    out.append((k,om,R,E,D,G,rho,np.mean([a['chi'] for a in A[:3]])))
    if R<=1.1: px+=list(ox);py+=list(pw)
    print(k,'om %.3f R %.3f ess %.0f LLA %.2f rmap %.2f rho_x %.2f chi %.2f'%out[-1][1:], 'tn',round(A[0]['tn'],1))
for n,T in(('mixed',[o for o in out if o[2]<=1.1]),('all',out)):
    a=np.array([o[1:] for o in T]);g=np.where(a[:,0]<=.05,a[:,3],a[:,4]);gm=lambda v:np.exp(np.log(v).mean());r=np.random.default_rng(0)
    b=[spearmanr(a[i,0],a[i,3])[0] for i in r.integers(0,len(a),(2000,len(a)))]
    print(n,len(a),'rho',spearmanr(a[:,0],a[:,3])[0],np.nanpercentile(b,[2.5,97.5]),'chi',spearmanr(a[:,6],a[:,3])[0],'gm LLA/rmap/gate',gm(a[:,3]),gm(a[:,4]),gm(g))
px,py=np.array(px),np.array(py);print('pointwise',spearmanr(px,py)[0],[(c,round(np.median(py[(px>c)&(px<=d)]),2),((px>c)&(px<=d)).sum()) for c,d in((0,.02),(.02,.05),(.05,.2),(.2,.5),(.5,1))])
pickle.dump(out,open('regout.pkl','wb'))
