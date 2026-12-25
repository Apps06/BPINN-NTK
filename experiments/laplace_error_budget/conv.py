from ns import *
for W in(32,256):
    p=NS(210,90,W,0);w=adam(p,p.w0,600);t=time.time();w,h=gn(p,w,400);r=p.res(w);f=p.factors(w);g=[a+b for a,b in zip(jt(f,r),w)];G=gram(f,f);Jg=jv(f,g);v=torch.linalg.solve(G+torch.eye(p.M,device=dv),Jg);st=[a-b for a,b in zip(g,jt(f,v))]
    print(W,'iters',len(h),'time',round(time.time()-t),'decrement (posterior sd^2)',float(dot(g,st)),'objective',[round(x[0],3) for x in h[::40]],'final',h[-1],flush=True)
