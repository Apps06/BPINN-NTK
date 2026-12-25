import run2; from run2 import *
def chain2(a):
    k,j=a;p=CF[k][1]();t,F,g=p.map(j);L=p.lap(t);rng=np.random.default_rng(500+j);tt=time.time()
    th,st=p.hmc(L,rng.standard_normal(p.P),700,4500,3,77*(j+1)+5,traj=2.,maxl=700)
    pickle.dump(dict(F=np.array([p.u(x) for x in th]),U=np.array([p.U(x)[0] for x in th[::4]]),chi=np.array([(p.res(x)**2).mean() for x in th[::4]]),st=st,mapU=F,mapu=p.u(t),time=time.time()-tt),open(f"sv/c_{k.replace('|','_')}_{j}.pkl",'wb'));print(k,j,time.time()-tt,st,flush=True)
if __name__=='__main__':
    with Pool(2) as P_: P_.map(chain2,[(k,j) for k in('P2|s=0.02','P2c|s=0.02','P2|s=inf') for j in range(4)],chunksize=1)
