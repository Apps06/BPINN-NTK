"""Does incomplete convergence change the budget? Same width-256 fit evaluated after more and more Gauss-Newton steps."""
import ns,json,torch,os,time
while 'NS DONE' not in open('ns.log').read(): time.sleep(20)
A0,G0=ns.adam,ns.gn;out=[]
for W,stages in((256,(20,80,200,700)),(1024,(50,100,350))):
    st={'w':None}
    def ad(p,w,steps,lr=3e-3): return A0(p,w,steps,lr) if st['w'] is None else st['w']
    ns.adam=ad;tot=0
    for k in stages:
        def g(p,w,iters,tol=0.,k=k): w,h=G0(p,w,k);st['w']=w;return w,h
        ns.gn=g;R=ns.study(W,0,210,90);tot+=k;R['total_gn']=tot;out.append(R);json.dump(out,open('conv.json','w'),indent=1)
        print(W,tot,'dec %.1f chi %.3f'%(R['decrement'],R['chi']),{m:(round(v['lin'],2),round(v['self'],1)) for m,v in R['m'].items()},flush=True)
print('CONV DONE')
