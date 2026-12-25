from new import *; from suite import CF; import pickle,sys; from multiprocessing import Pool
REP=['P2|s=0.02','P2c|s=0.02']; G=lambda k:(N.get(k) or CF[k][1])()
fn=lambda t,k,j:f"sv/{t}_{k.replace('|','_')}_{j}.pkl"
def go(a):
    c,k,j=a;f=fn(c,k,j)
    if os.path.exists(f): return a,'skip'
    try:
        p=G(k);t,F,g=p.map(j);L=p.lap(t);T0=time.time()
        if c=='c':
            r=np.random.default_rng(7000+j);th,st=p.hmc(L,r.standard_normal(p.P),1000,4000,2,991*(j+1),traj=2.,maxl=1000)
            d=dict(F=np.array([p.u(x) for x in th]),U=np.array([p.U(x)[0] for x in th]),st=st,mapU=F,mapu=p.u(t),time=time.time()-T0)
        else:
            Ju=p.ju(t);om=omega(p,L);r=np.random.default_rng(8000+j);D=p.draw(L,r.standard_normal((400,p.P)));T=rmap(p,L,400,r)
            d=dict(u=p.u(t),K=om[3],om=om[0],eu=np.array([p.u(t+x) for x in D]),rmap=np.array([p.u(x) for x in T]),time=time.time()-T0)
        pickle.dump(d,open(f,'wb'));return a,round(time.time()-T0)
    except Exception as e: return a,repr(e)
if __name__=='__main__':
    ks=[k for k in N if N[k]().D==1]+[k for k in N if N[k]().D==2]
    J=[('a',k,j) for k in ks+REP for j in range(3)]+[('c',k,j) for k in ks+REP for j in range(4)]
    with Pool(10) as q:
        for r in q.imap_unordered(go,J,chunksize=1): print(time.strftime('%H:%M:%S'),*r,flush=True)
    print('ALLDONE')
