import eng2; from suite import *; import resource
lib=C.CDLL('./libeng2_700.so');lib.energy.restype=C.c_double;eng2.LIB[700]=lib
for nm,s in(('full',.02),('missing side',np.inf)):
    p=p2(s,W=700,sp=.1);a=time.time();t=p.init(0)
    o=minimize(p.U,t,jac=True,method='L-BFGS-B',options=dict(maxiter=1500,maxcor=15,ftol=1e-13));t1=time.time()-a;t,F=p.gn(o.x,iters=40,tol=1e-10);t2=time.time()-a
    a=time.time();L=p.lap(t);t3=time.time()-a;a=time.time();om=omega(p,L);t4=time.time()-a
    ex=np.sin(pi*T2[:,0])*np.sin(pi*T2[:,1])
    print(nm,'P',p.P,'train',t1,t2,'jac+factor',t3,'K+omega',t4,'chi',(L['r']**2).mean(),'F',F,'gmax',np.abs(p.U(t)[1]).max(),'omega',om[:2],'rmse',np.sqrt(np.mean((p.u(t)-ex)**2)),'sd',np.sqrt(np.trace(om[3])/49),'GB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e6,flush=True)
