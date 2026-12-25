"""Refit one Q13 MAP per regime and evaluate its prior share next to the saved Q13 comparison with HMC."""
import sys,json,os
EX=os.path.dirname(os.path.dirname(os.path.abspath(__file__)));sys.path.insert(0,EX)
import q13_hmc_reference as q
import torch
torch.set_num_threads(1)
d=json.load(open(os.path.join(EX,'results','q13_hmc_reference.json')))
for s in d['config']['settings']:
    p,r=q.make_problem(s,3,0,120)
    m=q.train_map(r,p.sigma_prior,3)
    t=q.parameters_to_vector(m.parameters()).detach()
    J=q.jac_at(q.FlatModel(m),r,t)
    U=q.output_jacobian(m,q.X_TEST)
    V=torch.linalg.solve(J.T@J+torch.eye(t.numel())/p.sigma_prior**2,U.T)
    print(s,'share',float(V.square().sum()/(p.sigma_prior**2*(V*U.T).sum())), 'refit sd', float((V*U.T).sum(0).sqrt().mean()), 'saved',d['summary'][s]['lla'],flush=True)
