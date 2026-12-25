from suite import *
p=heat('final')
for j in range(3):
 t,F,g=p.map(j);L=p.lap(t);r=np.random.default_rng(900+j);r.standard_normal((400,p.P))
 out=[]
 for i in range(80):
    e=r.standard_normal(p.M);z=p.sp*r.standard_normal(p.P)
    a,x=p.gn(t,eps=e,z=z,iters=60,tol=1e-6)
    b,y=p.gn(a,eps=e,z=z,iters=300,tol=1e-10)
    out.append([x,y,np.linalg.norm(p.u(a)-p.u(b)),np.linalg.norm(p.u(a)),np.linalg.norm(p.u(b)),np.linalg.norm(p.U(a)[1]-p.jac(a)[1].T@e-p.iv*z)])
 print(j,F,omega(p,L)[0],np.percentile(out,[0,50,95,100],axis=0),flush=True)
