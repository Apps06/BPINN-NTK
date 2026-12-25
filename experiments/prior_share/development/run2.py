from meth import *; import pickle; from multiprocessing import Pool
def chain(a):
    k,j=a;fn=f"sv/c_{k.replace('|','_')}_{j}.pkl"
    if os.path.exists(fn): return
    p=CF[k][1]();t,F,g=p.map(j);L=p.lap(t);rng=np.random.default_rng(500+j);two=p.D==2;a=time.time()
    th,st=p.hmc(L,rng.standard_normal(p.P),500 if two else 700,2000 if two else 3000,2 if two else 3,77*(j+1),maxl=400 if two else 600)
    pickle.dump(dict(F=np.array([p.u(x) for x in th]),U=np.array([p.U(x)[0] for x in th[::4]]),chi=np.array([(p.res(x)**2).mean() for x in th[::4]]),st=st,mapU=F,mapu=p.u(t),time=time.time()-a),open(fn,'wb'))
def app(a):
    k,j=a;fn=f"sv/a_{k.replace('|','_')}_{j}.pkl"
    if os.path.exists(fn): return
    p=CF[k][1]();t,F,g=p.map(j);L=p.lap(t);Ju=p.ju(t);om=omega(p,L);rng=np.random.default_rng(900+j);n=400;D=p.draw(L,rng.standard_normal((n,p.P)));tm={}
    o=dict(u=p.u(t),K=om[3],K2=om[4],om=om[:2],mapU=F,chi=(L['r']**2).mean(),tn=np.linalg.norm(t)/p.sp)
    f=lambda T:np.array([p.u(x) for x in T])
    o['euclid']=f(t+D);a=time.time();T,o['bad']=retr(p,L,D);o['retr']=f(T);tm['retr']=time.time()-a
    a=time.time();o['rmap']=f(rmap(p,L,n,rng));tm['rmap']=time.time()-a
    if j==0:
        a=time.time();m,s=mfvi(p,t,rng);tm['mfvi']=time.time()-a;o['mfvi']=f(m+s*rng.standard_normal((n,p.P)))
        a=time.time();T,o['rfail']=riem(p,L,D[:100 if p.D==1 else 40]);tm['riem']=time.time()-a;o['riem']=f(T)
    if j==0: # ensemble members and their local Laplace covariances
        E=[];KS=[];Us=[]
        for q in range(10): tq,Fq,_=p.map(q);Lq=p.lap(tq);E.append(p.u(tq));KS.append(p.Sig(Lq,p.ju(tq)));Us.append(Fq)
        o['ens']=np.array(E);o['ensK']=np.array(KS);o['ensU']=np.array(Us)
    o['tm']=tm;pickle.dump(o,open(fn,'wb'))
def go(a):
    try: (chain if a[0]=='c' else app)(a[1:])
    except Exception as e: print(a,repr(e),flush=True)
    else: print(a,time.strftime('%H:%M:%S'),flush=True)
if __name__=='__main__':
    J=[]
    for k in CF:
        J+=[('a',k,j) for j in range(3)]
    ks=sorted(CF,key=lambda k:k[:2]=='P2' or k[:4]=='Heat' )
    J+=[('c',k,j) for k in ks for j in range(6 if k=='Burg' else 4)]
    with Pool(2) as P_: list(P_.imap_unordered(go,J,chunksize=1))
