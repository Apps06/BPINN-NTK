"""Tables behind README.md, from grid.csv, ns.json, conv.json and penalty.json. Usage: python summarise.py > RESULTS.md"""
import csv,json,collections,numpy as np
PDE=('poisson1','poisson3','advdiff','react','burgers','poisson2d','react2d');REG=('regress1','regress3','regress2d')
ME=('exact','block','kfac','tnt','diag','lastlayer');key=lambda r:(r['problem'],r['width'],r['prior'],r['seed'])
R=list(csv.DictReader(open('grid.csv')));bad={key(r) for r in R if float(r['chi'])>4};n=len({key(r) for r in R})
V=collections.defaultdict(list)
for r in R:
    if key(r) not in bad: V[r['problem'],r['method']].append(r)
def row(*c): print('| '+' | '.join(map(str,c))+' |')
def head(*c): row(*c);row(*['---']*len(c))
v=lambda p,m,k:np.array([float(r[k]) for r in V[p,m]])
print('# Results\n\nAll widths are root-mean-square predictive standard deviations.\n')
print(f'## Small problems\n\n{n} fits, {len(bad)} excluded because the mean squared standardized residual exceeds 4 ({dict(collections.Counter(b[0] for b in bad))}).')
for k,t in(('lin','Structural factor: linearized width / exact linearized width'),('self','Sampling factor: sampled width / own linearized width'),('sampled','Total: sampled width / exact linearized width')):
    print(f'\n{t}. Median [min, max] over fits.\n');head('problem','fits',*ME)
    for p in PDE+REG: row(p,len(V[p,'exact']),*['%.2f [%.2f, %.2f]'%(np.median(v(p,m,k)),v(p,m,k).min(),v(p,m,k).max()) for m in ME])
d=[r for p in PDE for r in V[p,'diag']];ok=[float(r['lin']) for r in d if abs(float(r['self'])-1)<.05]
print('\nDiagonal curvature agrees with its own linearization within 5%% in %.0f%% of the PDE fits. In those fits it is too wide by a median factor of %.1f (max %.0f).'%(100*len(ok)/len(d),np.median(ok),max(ok)))
print('\nRank-k truncation, all fits\n');head('k / effective dimension','fits','median structural factor','max')
L=[(int(r['method'][7:])/float(r['effdim']),float(r['lin'])) for (p,m),q in V.items() if m.startswith('lowrank') for r in q]
for a,b in((0,.5),(.5,1),(1,1e9)): z=[y for x,y in L if a<=x<b];row(f'{a} to {b}' if b<1e9 else 'at least 1',len(z),'%.3f'%np.median(z),'%.3f'%max(z))
def ns(f,t,s='total_gn'):
    print(f'\n## {t}\n');head('width','weights','rows','seed','Gauss-Newton steps','Newton decrement','mean sq. residual','exact: seconds','exact: GB',*[f'{m} s / n' for m in('exact','kfac','tnt','diag','lastlayer')])
    for r in json.load(open(f)):
        c=[('%.2f / %.1f'%(q['lin'],q['self']) if 'self' in q else '%.2f'%q['lin']) if (q:=r['m'].get(m)) else '-' for m in('exact','kfac','tnt','diag','lastlayer')]
        row(r['W'],r['P'],r['M'],r['seed'],r.get(s,r['gn_iters']),'%.3g'%r['decrement'],'%.3f'%r['chi'],'%.2f'%r['exact_s'],'%.2f'%(r['exact_mb']/1024),*c)
ns('ns.json','3D Navier-Stokes, final runs (s = structural, n = sampling factor)')
ns('conv.json','3D Navier-Stokes, same fit after more and more training')
ns('ns_300.json','3D Navier-Stokes, first runs with less training (superseded, kept for the record)')
print('\n## Function-space penalties\n\nLinearized and sampled width relative to the linearized width without a penalty, medians over fits.\n')
Z=[tuple(r) for r in json.load(open('penalty.json'))];g=collections.defaultdict(list)
for z in Z: g[z[0],z[2],z[3]].append(z)
head('problem','penalized quantity','penalty','fits','linearized','sampled')
for (p,o,l),q in g.items(): row(p,o,'%g'%l,len(q),*['%.2f'%np.median([z[i] for z in q]) for i in(4,5)])
