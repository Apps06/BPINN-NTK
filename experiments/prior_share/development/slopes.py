import pickle,numpy as np
class Reader(pickle.Unpickler):
 def find_class(self,m,n):
    if (m,n) in [('numpy._core.multiarray','scalar'),('numpy','dtype'),('numpy._core.multiarray','_reconstruct'),('numpy','ndarray')]:return super().find_class(m,n)
    raise ValueError(m,n)
res=Reader(open('expo.pkl','rb')).load()
fine=sorted({o['s'] for o in res})
for kind in('retrained','frozen'):
    R=[r for r in res if r['kind']==kind]; A=np.array([[ [r['k'] for r in R if r['seed']==k and r['s']==s][0] for s in fine] for k in range(5)]); x=np.log(fine)
    for c,nm in enumerate(('mean-norm','RMS','centred')):
        sl=[np.polyfit(x,np.log(A[k,:,c]),1)[0] for k in range(5)]; loc=(np.diff(np.log(A[:,:,c]),axis=1)/np.diff(x)); print(kind,nm,'slope %.3f +- %.3f'%(np.mean(sl),np.std(sl,ddof=1)/5**.5),'local',loc.mean(0).round(2),'max',loc.max().round(3))
R=[r for r in res if r['kind']=='retrained']
for key in('kw','astar'):
    B=np.array([[ [r[key] for r in R if r['seed']==k and r['s']==s][0] for s in fine] for k in range(5)]); sl=[np.polyfit(x[~np.isnan(B[k])],np.log(B[k][~np.isnan(B[k])]),1)[0] for k in range(5)]; print(key,'slope',np.mean(sl).round(3),'+-',(np.std(sl,ddof=1)/5**.5).round(3),'local',np.nanmean(np.diff(np.log(B),axis=1)/np.diff(x),axis=0).round(2),B.mean(0))
print('taus s=.8',[r['taus'].round(1) for r in R if r['s']==.8][0],'k',[r['k'][0].round(1) for r in R if r['s']==.8]); print('fit',[ [round(r['fit'],5) for r in R if r['s']==s][0] for s in fine],'g',max(r['g'] for r in R))
