import csv,numpy as np,collections,sys
R=list(csv.DictReader(open('grid.csv')));PDE=('poisson1','poisson3','advdiff','react','burgers','poisson2d','react2d');REG=('regress1','regress3','regress2d')
V=collections.defaultdict(list)
for r in R: V[r['problem'],r['method']].append(r)
q=lambda L,k:np.array([float(r[k]) for r in L if r[k]!=''])
fm=lambda x:'%.2f[%.2f,%.2f]'%(np.median(x),*np.percentile(x,[5,95])) if len(x) else '-'
def tab(k,ms=('exact','block','tnt','kfac','diag','lastlayer','lowrank5','lowrank10','lowrank20','lowrank40')):
    print('==',k)
    for p in PDE+REG: print('%-10s'%p,len(V[p,'exact']),*['%s:%s'%(m,fm(q(V[p,m],k))) for m in ms if len(q(V[p,m],k))])
if __name__=='__main__':
    for k in('lin','sampled','self','cov_err','resid','chi','effdim'): tab(k)
