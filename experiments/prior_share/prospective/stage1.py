from new import *; import json,hashlib,datetime; from multiprocessing import Pool
if __name__=='__main__':
    for k in('Darcy|full','AdvDiff|full','AllenCahn|free','Darcy2|full','Wave|full'):
        p=N[k]();t=p.init(3);v=np.random.default_rng(0).standard_normal(p.P);h=1e-5
        print('fd',k,np.linalg.norm((p.res(t+h*v)-p.res(t-h*v))/(2*h)-p.jac(t)[1]@v)/np.linalg.norm(p.jac(t)[1]@v))
    with Pool(8) as q: R=dict(q.imap(pred,N,chunksize=1))
    json.dump(dict(time=datetime.datetime.now().isoformat(),protocol_sha256=hashlib.sha256(open('PROTOCOL.md','rb').read()).hexdigest(),pred=R),open('predictions.json','w'),indent=1)
    for k,o in R.items(): print('%-16s om %s rank %s chi %s sd %s F %s g %.0e'%(k,np.round([z['om'] for z in o],4),np.round([z['rank'] for z in o],2),np.round([z['chi'] for z in o],3),np.round([z['sd'] for z in o],4),np.round([z['F'] for z in o],1),max(z['g'] for z in o)))
