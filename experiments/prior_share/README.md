# Prior share: when can linearized Laplace be trusted?

The prior share is the elasticity of the linearized Laplace standard deviation with respect to the prior scale: near 0
when physics and data determine a prediction, near 1 when the weight prior does. These experiments test whether it
predicts the distance D between linearized Laplace (LLA) and the posterior sampled by Hamiltonian Monte Carlo (HMC).
D is the 2-Wasserstein distance between Gaussian summaries, in units of the posterior spread.

- `development/`: 34 problems on which the index and its threshold were developed.
- `prospective/`: 22 problems with new operators or settings. The protocol, predictions and code were fixed before sampling.
- `bound_checks/`: numerical checks of a bound on the LLA error by quadrature.
- `q13_share_check.py`: the prior share for the four regimes of `../q13_hmc_reference.py` (output in the `.txt` file).

## Prospective result (`prospective/analyse_output.txt`)

| Hypothesis fixed in advance | Outcome |
| --- | --- |
| H1: the share ranks the LLA error | holds: Spearman 0.96, 95% interval 0.72 to 1.00, 11 problems |
| H2: it ranks better than four simpler indicators | holds: the next best reaches 0.46 |
| H3: switching to randomized MAP above a share of 0.05 lowers the error | **fails**: geometric mean D 0.121, against 0.109 for always using LLA |
| H4: no unflagged problem with share up to 0.05 has D above 0.5 | holds: largest 0.47 |

## Limits

- The 11 problems are all one-dimensional. HMC met the quality criteria on none of the seven new two-dimensional problems.
- The rank check is essential. With the two flagged usable problems included, the correlation drops to 0.25 (-0.47 to 0.99).
- Two 2D problems of the development set were rerun with better sampling and still did not mix, so their references are not reliable.
- The development study had 1,308 flagged HMC trajectories in 18 of its 27 included problems; the prospective test had none.

## Reproduce

    cd prospective
    sha256sum -c FROZEN.sha256   # files fixed before sampling
    sh build.sh
    python analyse.py            # uses the stored draws in sv/

`python run.py` skips results that exist in `sv/`; from scratch it takes about 40 CPU hours. In `development/`, run
`sh build.sh`, then `run2.py`, `longrun.py`, `an4.py`, `an6.py`. The raw chains of the development study (124 MB) are not
available here, so `chk.py` and `regan.py` need a rerun; `an6.py` and `audit.py` work from the stored summaries.
`FROZEN.sha256` was written on the machine that ran the test and is not an independent timestamp.
Only load the `.pkl` files if you trust this repository.
