"""3D Navier-Stokes (ABC flow), exact linearized GGN Laplace WITHOUT forming the residual Jacobian.
Each residual row's gradient for a layer is G_m = sum_s z_ms a_ms^T (s = value, 3 derivatives, Laplacian), so
G G^T = sum_ss' (z.z')(a.a'), and the M x M dual system costs memory O(M S W), not O(M P)."""
import torch,math,time,json,sys,numpy as np
torch.set_default_dtype(torch.float64);dv='cuda';NU=.05;SP,SB=.05,.01
def flow(x):
    p=math.pi*x;u=torch.sin(p[:,2])+torch.cos(p[:,1]);v=torch.sin(p[:,0])+torch.cos(p[:,2]);w=torch.sin(p[:,1])+torch.cos(p[:,0]);return torch.stack([u,v,w,1.5-.5*(u*u+v*v+w*w)],1)
class NS:
    def __init__(s,ni,nb,W,seed,depth=4):
        r=np.random.default_rng(seed+100);s.xi=(.02+.96*torch.quasirandom.SobolEngine(3,scramble=True,seed=seed).draw(ni).double()).to(dv);F=[]
        for ax in range(3):
            for v in(0.,1.): q=r.uniform(size=(nb//6,3));q[:,ax]=v;F.append(q)
        s.xb=torch.tensor(np.vstack(F),device=dv);g=torch.linspace(.1,.9,5);s.xt=torch.stack([q.reshape(-1) for q in torch.meshgrid(g,g,g,indexing='ij')],1).to(dv)
        s.f=NU*math.pi**2*flow(s.xi)[:,:3];s.yb=flow(s.xb);d=[3]+[W]*depth+[4];s.sh=[(d[i+1],d[i]+1) for i in range(len(d)-1)];s.sc=[torch.cat([torch.full((b-1,),1/math.sqrt(b-1)),torch.ones(1)]).to(dv) for _,b in s.sh]
        G=torch.Generator(dv).manual_seed(seed);s.G=G;s.P=sum(a*b for a,b in s.sh);s.w0=[torch.cat([torch.randn(a,b-1,device=dv,generator=G),torch.zeros(a,1,device=dv)],1) for a,b in s.sh]
        s.M=4*(ni+len(s.xb))
    def fwd(s,w,x,jet): # w whitened; returns whitened layer inputs a, layer output jets z
        N=len(x);S=5 if jet else 1;a=torch.zeros(N,S,4,device=dv);a[:,0,:3]=x;a[:,0,3]=1
        if jet:
            for k in range(3): a[:,1+k,k]=1
        A,Z=[],[]
        for l,(W_,c) in enumerate(zip(w,s.sc)):
            at=a*c;z=at@W_.mT;A.append(at);Z.append(z)
            if l<len(w)-1:
                h=torch.tanh(z[:,0]);s1=1-h*h;H=torch.empty(N,S,z.shape[2]+1,device=dv);H[:,:,-1]=0;H[:,0,-1]=1;H[:,0,:-1]=h
                if jet: d=z[:,1:4];H[:,1:4,:-1]=s1[:,None]*d;H[:,4,:-1]=s1*z[:,4]-2*h*s1*(d*d).sum(1)
                a=H
        return A,Z
    def out2res(s,o): # o (N,5,4) -> 4 residuals
        U=o[:,0,:3];adv=torch.einsum('nk,nki->ni',U,o[:,1:4,:3]);return torch.cat([adv+o[:,1:4,3]-NU*o[:,4,:3]-s.f,(o[:,1,0]+o[:,2,1]+o[:,3,2])[:,None]],1)/SP
    def res(s,w): return torch.cat([s.out2res(s.fwd(w,s.xi,1)[1][-1]).reshape(-1),((s.fwd(w,s.xb,0)[1][-1][:,0]-s.yb)/SB).reshape(-1)])
    def cot(s,w,Z,C,jet): # C (N,4,S,4) cotangents on output jets -> list of (N,4,S,dout)
        out=[None]*len(w);zb=C;out[-1]=zb
        for l in range(len(w)-2,-1,-1):
            Hb=zb@(w[l+1][:,:-1]*s.sc[l+1][:-1]);z=Z[l];h=torch.tanh(z[:,0]);s1=1-h*h;s2=-2*h*s1;s3=-2*s1*s1-2*h*s2;zb=torch.empty_like(Hb)
            if jet:
                d=z[:,1:4];zb[:,:,4]=s1[:,None]*Hb[:,:,4];zb[:,:,1:4]=s1[:,None,None]*Hb[:,:,1:4]+2*(s2[:,None]*d)[:,None]*Hb[:,:,4:]
                zb[:,:,0]=s1[:,None]*Hb[:,:,0]+((s2[:,None]*d)[:,None]*Hb[:,:,1:4]).sum(2)+(s3*(d*d).sum(1)+s2*z[:,4])[:,None]*Hb[:,:,4]
            else: zb[:,:,0]=s1[:,None]*Hb[:,:,0]
            out[l]=zb
        return out
    def factors(s,w):
        A,Z=s.fwd(w,s.xi,1);o=Z[-1];n=len(o);C=torch.zeros(n,4,5,4,device=dv)
        for i in range(3):
            C[:,i,0,:3]+=o[:,1:4,i];C[:,i,4,i]=-NU;C[:,i,1+i,3]=1;C[:,3,1+i,i]=1
            for k in range(3): C[:,i,1+k,i]+=o[:,0,k]
        gi=(A,s.cot(w,Z,C/SP,1));A,Z=s.fwd(w,s.xb,0);C=torch.eye(4,device=dv).expand(len(s.xb),4,4)[:,:,None]/SB;return [gi,(A,s.cot(w,Z,C,0))]
    def ofac(s,w): A,Z=s.fwd(w,s.xt,0);C=torch.eye(4,device=dv).expand(len(s.xt),4,4)[:,:,None]*1.;return [(A,s.cot(w,Z,C,0))]
def gram(P,Q,ls=None,ch=64):
    B=[]
    for A,Z in P:
        row=[]
        for A2,Z2 in Q:
            n,S=A[0].shape[:2];m,S2=A2[0].shape[:2];K=torch.zeros(n*4,m*4,device=dv)
            for l in(range(len(A)) if ls is None else ls):
                for i in range(0,n,ch):
                    a=A[l][i:i+ch];z=Z[l][i:i+ch];b=len(a);k=(a.reshape(b*S,-1)@A2[l].reshape(m*S2,-1).mT).view(b,1,S,m,1,S2);q=(z.reshape(b*4*S,-1)@Z2[l].reshape(m*4*S2,-1).mT).view(b,4,S,m,4,S2);K[i*4:(i+b)*4]+=(k*q).sum((2,5)).reshape(b*4,m*4)
            row.append(K)
        B.append(torch.cat(row,1))
    return torch.cat(B,0)
def jt(F,v): # J^T v, per layer; v (M,) or (M,n)->list of (dout,din)
    out=None;i=0
    for A,Z in F: n=len(A[0]);c=v[i:i+4*n].view(n,4);i+=4*n;g=[torch.einsum('nc,ncsi,nsj->ij',c,z,a) for a,z in zip(A,Z)];out=g if out is None else [x+y for x,y in zip(out,g)]
    return out
def jv(F,w): return torch.cat([sum(torch.einsum('ncsi,nsi->nc',z,a@x.mT) for a,z,x in zip(A,Z,w)).reshape(-1) for A,Z in F])
def dot(a,b): return sum((x*y).sum() for x,y in zip(a,b))
def adam(p,w,steps,lr=3e-3):
    q=[x.clone().requires_grad_(True) for x in w];opt=torch.optim.Adam(q,lr=lr);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,steps,lr*.05)
    for _ in range(steps): opt.zero_grad();L=.5*(p.res(q)**2).sum()+.5*sum((x*x).sum() for x in q);L.backward();opt.step();sch.step()
    return [x.detach() for x in q]
def gn(p,w,iters=150,tol=0.):
    r=p.res(w);F=float(.5*r@r+.5*dot(w,w));mu=1.;h=[]
    for it in range(iters):
        f=p.factors(w);G=gram(f,f);g=[a+b for a,b in zip(jt(f,r),w)];gn_=math.sqrt(dot(g,g));h.append((F,gn_));Jg=jv(f,g);acc=False
        if gn_<1e-6*max(1,math.sqrt(F)): break
        for _ in range(12):
            lam=1+mu;v=torch.linalg.solve(G+lam*torch.eye(len(G),device=dv),Jg);st=[-(a-b)/lam for a,b in zip(g,jt(f,v))];c=[a+b for a,b in zip(w,st)];rc=p.res(c);Fc=float(.5*rc@rc+.5*dot(c,c))
            if Fc<F: acc=True;break
            mu=max(4*mu,1e-3)
        if not acc: break
        dec=-dot(g,st);dF=F-Fc;w,r,F=c,rc,Fc;mu=mu/5 if mu>1e-6 else 0.
        if dF<1e-11*F: break
        if mu<1e-2 and dec<tol: break   # Newton decrement in squared posterior sd
    return w,h
def sync(): torch.cuda.synchronize();return time.time()
STEPS=lambda W,M:300 if W>=2000 else 700 if W>=1000 or M>2500 else 1500
def study(W,seed,ni,nb,full=True,ns=60,steps=600):
    p=NS(ni,nb,W,seed);t0=sync();w=adam(p,p.w0,steps);w,h=gn(p,w,STEPS(W,p.M),1.);t1=sync();torch.cuda.reset_peak_memory_stats()
    r=p.res(w);f=p.factors(w);o=p.ofac(w);G=gram(f,f);I=torch.eye(p.M,device=dv);Koo=gram(o,o);Kor=gram(o,f);ch=torch.linalg.cholesky(G+I);K=Koo-Kor@torch.cholesky_solve(Kor.mT,ch);t2=sync();mem=torch.cuda.max_memory_allocated()/2**20
    g_=[a+b for a,b in zip(jt(f,r),w)];v_=torch.cholesky_solve(jv(f,g_)[:,None],ch)[:,0];dec=float(dot(g_,[a-b for a,b in zip(g_,jt(f,v_))]));d0=K.diagonal().sqrt();sd=float(K.trace().sqrt());u0=p.fwd(w,p.xt,0)[1][-1][:,0];ev=torch.linalg.eigvalsh(G).clamp_min(0);ex=flow(p.xt)
    R=dict(W=W,P=p.P,M=p.M,seed=seed,train_s=t1-t0,exact_s=t2-t1,exact_mb=mem,dense_J_mb=p.M*p.P*8/2**20,obj=h[-1][0],grad=h[-1][1],decrement=dec,gn_iters=len(h),chi=float((r**2).mean()),rmse_rel=float(((u0-ex)**2).mean().sqrt()/(ex**2).mean().sqrt()),effdim=float((ev/(ev+1)).sum()),sd_rel=sd/math.sqrt(500)/float((ex**2).mean().sqrt()),m={})
    def rec(n,C,draw,tm=None):
        v=C.diagonal().clamp_min(0).sqrt();q=dict(lin=float(C.trace().sqrt())/sd,lin_min=float((v/d0).min()),lin_max=float((v/d0).max()),cov_err=float((C-K).norm()/K.norm()));
        if tm: q['s']=tm
        if draw:
            Y,Ln,Rs=[],[],[]
            for _ in range(ns): d=draw();c=[a+b for a,b in zip(w,d)];Y.append(p.fwd(c,p.xt,0)[1][-1][:,0].reshape(-1));Ln.append(jv(o,d));Rs.append(float((p.res(c)**2).mean()))
            a=float(torch.stack(Y).var(0).sum().sqrt());b=float(torch.stack(Ln).var(0).sum().sqrt());q.update(lin_mc=b/sd,sampled=a/sd,self=a/b,resid=float(np.median(Rs)))
        R['m'][n]=q
    rn=lambda *s_:torch.randn(*s_,device=dv,generator=p.G)
    def dex(): z=[rn(*x) for x in p.sh];v=torch.cholesky_solve((jv(f,z)+rn(p.M))[:,None],ch)[:,0];return [a-b for a,b in zip(z,jt(f,v))]
    rec('exact',K,dex)
    if full:
        t=sync();D=[torch.ones(*x,device=dv) for x in p.sh]
        for A,Z in f:
            for l,(a,z) in enumerate(zip(A,Z)):
                cs=max(1,int(2e8//(4*8*p.sh[l][0]*p.sh[l][1])))
                for i in range(0,len(a),cs): D[l]+=(torch.einsum('ncsi,nsj->ncij',z[i:i+cs],a[i:i+cs])**2).sum((0,1))
        tD=sync()-t;C=torch.zeros_like(K);A,Z=o[0]
        for l in range(len(A)):
            z,a=Z[l][:,:,0],A[l][:,0];X=torch.empty(500,500,device=dv);n=len(a);dj=1/D[l]
            # C = sum_ij z_i z'_i a_j a'_j /D_ij
            aa=(a[:,None]*a[None]).reshape(n*n,-1)@dj.mT;C+=torch.einsum('nci,mdi,nmi->ncmd',z,z,aa.view(n,n,-1)).reshape(500,500)
        rec('diag',C,lambda:[rn(*x)/d.sqrt() for x,d in zip(p.sh,D)],tD)
        last=[len(p.sh)-1];t=sync();Gl=gram(f,f,last);kl=gram(o,f,last);cl=torch.linalg.cholesky(Gl+I);C=gram(o,o,last)-kl@torch.cholesky_solve(kl.mT,cl)
        def dl(): z=[torch.zeros(*x,device=dv) for x in p.sh];z[-1]=rn(*p.sh[-1]);v=torch.cholesky_solve((jv(f,z)+rn(p.M))[:,None],cl)[:,0];g=jt(f,v);z[-1]=z[-1]-g[-1];return z
        rec('lastlayer',C,dl,sync()-t)
        for nm in('kfac','tnt'):
            t=sync();E=[];C=torch.zeros_like(K)
            for l,(do,di) in enumerate(p.sh):
                if nm=='kfac': # KFAC-expand with interior and boundary merged into one Kronecker term
                    B=sum(torch.einsum('ncsi,ncsj->ij',Z[l],Z[l]) for A,Z in f);Aa=4*sum(torch.einsum('nsi,nsj->ij',A[l],A[l]) for A,Z in f);nt=sum(4*A[l].shape[0]*A[l].shape[1] for A,Z in f)
                else:
                    B=Aa=0
                    for A,Z in f: k=torch.einsum('nsi,nti->nst',A[l],A[l]);B=B+torch.einsum('ncsi,nst,nctj->ij',Z[l],k,Z[l]);k=torch.einsum('ncsi,ncti->nst',Z[l],Z[l]);Aa=Aa+torch.einsum('nsi,nst,ntj->ij',A[l],k,A[l])
                    nt=B.trace()
                eB,uB=torch.linalg.eigh(B);eA,uA=torch.linalg.eigh(Aa);H=1/(torch.outer(eB.clamp_min(0),eA.clamp_min(0))/nt+1);E.append((uB,uA,H));A,Z=o[0];z=Z[l][:,:,0]@uB;a=A[l][:,0]@uA;n=len(a)
                aa=(a[:,None]*a[None]).reshape(n*n,-1)@H.mT;C+=torch.einsum('nci,mdi,nmi->ncmd',z,z,aa.view(n,n,-1)).reshape(500,500)
            rec(nm,C,lambda:[u@(rn(*x)*H.sqrt())@v.mT for x,(u,v,H) in zip(p.sh,E)],sync()-t)
    return R
if __name__=='__main__':
    if sys.argv[1]=='test':
        p=NS(12,12,8,0);w=[x+.1*torch.randn_like(x) for x in p.w0];f=p.factors(w);z=[torch.randn_like(x) for x in w];h=1e-6;fd=(p.res([a+h*b for a,b in zip(w,z)])-p.res([a-h*b for a,b in zip(w,z)]))/(2*h);print('J fd',float((jv(f,z)-fd).norm()/fd.norm()))
        x=p.xi.clone().requires_grad_(True);net=lambda x:p.fwd(w,x,0)[1][-1][:,0];o=net(x);o5=p.fwd(w,p.xi,1)[1][-1];g=torch.stack([torch.autograd.grad(o[:,i].sum(),x,create_graph=True)[0] for i in range(4)],2);lap=torch.stack([sum(torch.autograd.grad(g[:,k,i].sum(),x,retain_graph=True)[0][:,k] for k in range(3)) for i in range(4)],1);print('jets',float((g-o5[:,1:4]).norm()/g.norm()),float((lap-o5[:,4]).norm()/lap.norm()))
        I=torch.eye(p.P,device=dv);J=torch.stack([jv(f,[q.view(*s_) for q,s_ in zip(e.split([a*b for a,b in p.sh]),p.sh)]) for e in I],1);O=torch.stack([jv(p.ofac(w),[q.view(*s_) for q,s_ in zip(e.split([a*b for a,b in p.sh]),p.sh)]) for e in I],1);Kd=O@torch.linalg.solve(J.mT@J+I,O.mT);G=gram(f,f);kr=gram(p.ofac(w),f);K=gram(p.ofac(w),p.ofac(w))-kr@torch.linalg.solve(G+torch.eye(p.M,device=dv),kr.mT);print('exact vs dense',float((K-Kd).norm()/Kd.norm()),'P',p.P)
        t=time.time();print(json.dumps(study(32,0,210,90),indent=0)[:3500]);print(time.time()-t)
    else:
        out=[];J=[(W,s,210,90) for W in(32,128,256,410) for s in range(3)]+[(1024,s,210,90) for s in range(3)]+[(256,0,m,90) for m in(60,120,420,840)]+[(2048,0,210,90)]
        for a in J:
            try: R=study(*a,full=a[0]<2048);out.append(R);json.dump(out,open('ns.json','w'),indent=1);print(a,'P',R['P'],'M',R['M'],'train %.0fs exact %.2fs %.0fMB (dense %.0fMB) chi %.2f dec %.2f rmse %.4f'%(R['train_s'],R['exact_s'],R['exact_mb'],R['dense_J_mb'],R['chi'],R['decrement'],R['rmse_rel']),{k:(round(v['lin'],2),round(v['sampled'],1)) for k,v in R['m'].items()},flush=True)
            except Exception as e: print(a,repr(e)[:300],flush=True);torch.cuda.empty_cache()
        print('NS DONE')
