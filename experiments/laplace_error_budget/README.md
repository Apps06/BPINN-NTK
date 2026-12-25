# Laplace error budget: weight sampling versus curvature structure

How much of the error of a Laplace approximation for a PINN comes from simplifying the curvature matrix, and how much
from evaluating the network at sampled weights? The reference everywhere is linearized Laplace with the exact
Gauss-Newton matrix. Nothing here is compared with the true posterior.

`total = structural x sampling`, with structural = linearized width / exact linearized width, and
sampling = sampled width / own linearized width.

## Findings ([RESULTS.md](RESULTS.md) has every number)

- Sampling weights widens the error bars by a median factor of 54 to 102 on seven PDE problems and by about 200 on 3D Navier-Stokes.
- Linearized KFAC is within 0.94 to 1.39 of the exact width on the PDE problems, and up to 1.5 on Navier-Stokes with 3.2 million weights.
- Diagonal curvature agrees with its own linearization in 63% of the PDE fits while being about 10 times too wide.
- The exact linearized predictive for 12.6 million weights and 1,200 residual rows took 6.5 s and 0.78 GB.
- Plain regression controls behave the same way, so this is not specific to PINNs.

## Limits

- 34 of 450 small fits are excluded because they did not fit their data; 33 of them are one regression target.
- Before full convergence KFAC and the diagonal look worse than they are. `ns_300.json` holds first runs that were stopped
  too early and are superseded by `ns.json`. Some drift remains at width 1024, and the width-2048 fit did not converge
  (it documents cost only).
- In `ns.py` the tolerance on the Newton decrement never triggered: every fit used its full number of steps.
- The training time stored for the run with 3,720 rows includes hours in which the laptop slept.

## Files

| Script | Output | Purpose |
| --- | --- | --- |
| `build.sh` | `lib*.so` | compile the C kernels (gcc), run first |
| `grid.py 4` | `grid.csv` | 10 problems, widths 16/32/64, 3 prior scales, 5 seeds, 10 methods |
| `mech.py` | `mech.json` | share of the prior weight variance that each curvature keeps |
| `penalty.py` | `penalty.json` | function-space penalties |
| `expo.py` | `expo.pkl` | growth of the second-order term with the prior scale |
| `ns.py test`, `ns.py run` | `ns.json`, `ns.log` | 3D Navier-Stokes (PyTorch, CUDA, about 6 GB) |
| `conv2.py` | `conv.json` | the same fits after more and more training |
| `summarise.py` | `RESULTS.md` | all tables |
| `pilot/` | `pilot.csv` | exploratory runs that preceded the grid (build there with `sh build.sh`) |

`ns.py test` checks Jacobian products against finite differences, derivative channels against automatic
differentiation, and the factored exact predictive against a dense solve. Needs numpy and scipy.
