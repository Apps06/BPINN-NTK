from suite import *
rk=lambda p,t:(lambda s:(s>1e-6*s[0]).sum())(np.linalg.svd(np.r_[p.jac(t)[1],p.ju(t)],compute_uv=False))
for k in CF:
    p=CF[k][1]();o=[]
    for j in range(3):
        t=p.map(j)[0];r=np.random.default_rng(j);o.append(rk(p,t)/np.mean([rk(p,t+.1*p.sp*r.standard_normal(p.P)) for _ in range(5)]))
    print(k,np.round(o,2),flush=True)
