# Prospective test, frozen before any reference sampling

Purpose: test the v2 paper's rule on operators and settings it never used. Nothing below may change after HMC starts.

Frozen from v2: tanh 2x16 network, prior scale 0.2 (1D) / 0.3 (2D), three MAPs (seeds 0,1,2), mean prior share,
gate c = 0.05 (LLA if share <= c, otherwise randomized MAP with 400 draws), metric D, test grids, MAP optimizer.

Rank check (fixed here): numerical rank of [J_R; J_u] at relative tolerance 1e-6, divided by the mean rank after five
perturbations of size 0.1*sigma_p. Flag as collapsed when the ratio is below 0.70. A problem is flagged if any MAP is.

Reference: HMC, 4 chains from different optima, target acceptance 0.95 (v2 used 0.85), 1000 warm-up + 4000 draws,
trajectory 2.0, at most 1000 steps. Usable (primary): max rank-normalized split R-hat < 1.01 and min bulk ESS >= 400 over ALL
test points and over squared projections on the three leading posterior directions, and divergences < 0.1% of draws.
Usable (secondary): R-hat < 1.05 and ESS >= 100, same divergence rule. Unusable cases are listed, never dropped silently.

Hypotheses
H1 Spearman(share, D of LLA) is positive over usable, unflagged problems, 95% bootstrap interval above 0.
H2 Share ranks D better than RMS predictive SD, posterior/prior variance ratio, effective dimension and MAP residual.
H3 Geometric-mean D of the gate is below LLA and below always-randomized-MAP.
H4 No unflagged problem with share <= 0.05 has D > 0.5.
All four are reported whatever the outcome.
