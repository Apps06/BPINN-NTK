# BPINN-NTK Gravitational Waves — Gap Analysis & Implementation Plan

> **Branch:** `frontend-implementation`  
> **Scope:** Full audit of the current implementation (`frontend/`, `scripts/`, `data/ligo_gwosc/`, `experiments/`, docs) against the project goals in the session chat logs and the verified BPINN-NTK research suite (`experiments/results/*.json`, `299/299` checks).

---

## 1. Executive Summary

The repository currently has a working **v0 prototype** of the zero-build Gravitational Waves BPINN-NTK observatory frontend (`frontend/index.html`, `engine.js`, `pipeline.js`, `evaluate.js`), a real LIGO GWOSC data fetcher (`scripts/fetch_ligo_gwosc.py`), and an offline PyTorch BPINN exporter (`scripts/export_gw_frontend.py`).

However, a line-by-line audit reveals **substantial gaps** across six dimensions:
1. **Scientific & Factual Discrepancies (Critical):** Several benchmark numbers, timings, method names, and file paths displayed in `frontend/index.html` do **not** match the verified `experiments/results/*.json` outputs (e.g., 3D Navier–Stokes timings and Diagonal/KFAC ratios, Burgers HMC table values, nonexistent script names, and "Implicit" vs. "Initialisation" for INSP).
2. **Posterior Engine & Model Export Shortcuts (Critical):** All four exported models per family (`dual_svd`, `homotopy`, `insp`, `euclidean`) share the **exact same weights and SVD factors**; `train_gw_bpinn` only computes the data Jacobian `J_u` (omitting the physics residual Jacobian `J_res` and `null(J_res)`), artificially clamps `κ = 0.35`, and `engine.js` approximates `insp`, `homotopy`, and `euclidean` with hardcoded heuristics rather than true null-space sampling and Gauss–Newton manifold retraction.
3. **GW Signal Processing & Visualization Shortcuts (High):** Gallery cards (`gw1.jpg`–`gw8.jpg`) plot a Gaussian-smoothed heuristic band rather than real Dual-SVD BPINN posteriors; the interactive `#play` merger uses hardcoded formulas (`κ = 0.78`, synthetic sine drift); `pipeline.js` lacks browser-side FFT bandpass/whitening and `alignPeak`; and `GW170814` is missing Virgo (`V1`) despite being described as a 3-detector observation.
4. **Frontend Bugs & Missing UI Features (Medium):** Duplicate HTML `id="run"` (button vs. section), `out.draws` computed but never rendered, `trueMf`/`trueChif` parsed from `labels.csv` but never plotted on the remnant chart, `m.u0` stale-cache bug across heterogeneous time grids, `α`-slider concurrency issues, no `file://` warning banner, and no file download (`.csv`/`.json`/`.svg`).
5. **Testing & Audit Coverage (Medium):** No automated GW experiment JSON (`experiments/results/q16_gw_ligo.json`), no `verify_worklog.py` checks for frontend/GW metrics (despite the footer claiming full verification), and no automated Node/browser tests for the Web Worker and UI.
6. **Documentation Drift (Low):** `README.md` and `ROADMAP.md` still state *"Nothing here is a gravitational-wave result"*, and there is no `frontend/README.md`.

---

## 2. Detailed Gap Analysis

### Category 1 — Scientific Integrity & Data Fidelity (Critical)

| # | Location | Current State | Verified Reality / Required Fix |
|---|---|---|---|
| **1.1** | `frontend/index.html` (L167, L618, L1017–1021, L1054–1060) | Claims 508,814-param 3D Navier–Stokes Dual-SVD takes **3.8 s** (Nyström `r=120`: **1.41 s**, `0.994`), and claims **Diagonal GGN = 0.008** ("99% variance collapse") and **KFAC = 0.214**. | In `experiments/results/q14_3d_navier_stokes_500k_v2.json` (`width=410, P=508,814, M=1,200`): `jac_s = 72.3 s`, Nyström `k=250` (`24.08 s`, std-ratio `5.903×`), `k=400` (`66.97 s`, std-ratio `1.824×`), **Diagonal GGN = 38.58×** (massive over-estimation, not collapse), **KFAC = 2.125×**, **Last-Layer = 0.487×**, **Row-Space Subspace = 1.002×** (lin_sd `0.00613` vs exact `0.00612`). Must source all table/bar numbers directly from a generated `frontend/data/benchmarks.json` built from `experiments/results/*.json`. |
| **1.2** | `frontend/index.html` (L1005–1011) | Hardcoded HMC table (`R.hmc`) lists Burgers `Std-Ratio vs HMC` as LLA `0.982`, Homotopy-MC `0.991`, Deep Ensemble `0.714`, MFVI `0.342`, Euclidean `1.840`, PPC `32,100.0`, Inverse `ν` error `0.014–0.095`. | In `experiments/results/q15_homotopy_baselines.json`: Burgers `sd_ratio_vs_hmc` is **LLA `1.091`** (cov95 `0.878`, PPC `0.201`), **Homotopy-MC `1.151`** (cov95 `0.890`, PPC `0.217`), **Deep Ensemble `0.572`** (cov95 `0.622`, PPC `0.120`), **MFVI `4.840`** (cov95 `1.000`, PPC `2.314`), **Euclidean Laplace `62.363`** (cov95 `1.000`, PPC `185.5`). Inverse Burgers `nu_abs_err` is `0.0020–0.0036` and `nu_sd_over_hmc` is `1.052` (LLA), `1.019` (Homotopy-MC), `0.061` (Deep Ensemble), `0.704` (MFVI). Also add the **Under-determined PDE** tab where Homotopy-MC beats LLA (`cov_err 0.384` vs `0.595`, `sd_ratio 0.793` vs `0.673`). |
| **1.3** | `frontend/index.html` (L1035–1039) | `TAU` regime cards (`α = 0.5, 2.0, 5.0`) use invented numbers (`418×`, `32,100×`, `41.2%`). | Populate from verified `study_results.json` / `q14_3d_navier_stokes_500k_v2.json` / `q16_gw_ligo.json` sweeps so every number is traceable to JSON. |
| **1.4** | `frontend/index.html` (L978–982) | Pipeline cites nonexistent files: `bpinn/laplace.py`, `experiments/q1_q2_contraction.py`, `experiments/q4_ppc_diagnostic.py`. | Replace with actual repository paths: `experiments/core.py` & `experiments/q14_3d_navier_stokes_500k.py`, `experiments/run_study.py` & `experiments/q6_scaling.py`, `experiments/run_study.py` (Part E). |
| **1.5** | `frontend/index.html` (L980, L996, L1086) & `frontend/engine.js` (L251) | Expands **INSP** as *"Implicit Null-Space Prior"*. | In `README.md`, `ROADMAP.md`, `WORKLOG.md`, and `THEORY.md`, INSP is **"Initialisation Null-Space Prior"** (built from `null(J_res(θ₀))`). Standardize everywhere. |
| **1.6** | `frontend/index.html` (L170–171) & `frontend/pipeline.js` (L9–16) | Hero stat `0.946` and `MODELS[].cov95` (`0.946, 0.952, 0.938, 0.412...`) are hardcoded constants, not empirically measured on the LIGO/Kerr datasets. | Compute actual empirical coverage, PPC, RMSE, and ROC-AUC in `scripts/export_gw_frontend.py` across the bundled LIGO/Kerr suites, write them into `models/*.json` and `benchmarks.json`, and display those verified numbers. |

---

### Category 2 — BPINN-NTK Modeling & Browser Posterior Engine (Critical)

| # | Location | Current State | Required Fix |
|---|---|---|---|
| **2.1** | `scripts/export_gw_frontend.py` (L429–440) | Exports the **exact same** `tr_imr` / `tr_qnm` weights & SVD factors into all 4 bundles per family (`dual_svd`, `homotopy`, `insp`, `euclidean`). | Train a distinct **INSP-regularized** BPINN (using `null(J_res(θ₀))` penalty `λ` at initialization, matching `q9_non_gaussian.py` / `q9_fourier.py`) so `insp_*` has genuinely different weights, curvature `κ`, and null-space spectrum. Export shared base weights + method-specific posterior factors cleanly. |
| **2.2** | `scripts/export_gw_frontend.py` (L153–164) | Computes `J_u` (data Jacobian only) despite the comment *"Exact Dual-SVD of data + physics Jacobian"*. Never forms `J_phys` or `J_res = [J_u / σ_y; J_phys / σ_r]`. | Compute the full stacked residual Jacobian `J_res` combining data rows and Kerr ringdown ODE residual rows (`d²u/dt² + 2γ du/dt + (ω² + γ²)u`), compute its Dual-SVD `(U_res, S_res, V_res)`, and store both `J_u` projection factors (`U_u`, `V_r`, `S_r`) and the exact prior precision / null-space geometry. |
| **2.3** | `scripts/export_gw_frontend.py` (L165–189) | Only perturbs weights along the top-24 row-space vectors `V_r` and clips `κ` to `[0.35, 2.5]` — yielding `κ = 0.35`, `α* = 8.16`, which **hides** the null-space curvature mechanism! | Measure `τ(α)` and `κ` using **full-parameter-space** posterior draws `δ = V_r (post_std ⊙ z_row) + σ_prior (I - V_r V_rᵀ) z_full` (exact Dual-SVD sampling identity from `experiments/q14_3d_navier_stokes_500k.py`). Remove the `[0.35, 2.5]` clamp so `κ` reflects the true trained network curvature (`κ > 1`, `α* < 1`), matching the paper's central thesis. |
| **2.4** | `frontend/engine.js` (L242–292) | Method implementations are heuristic proxies: `dual_svd` multiplies by `0.42`; `insp` adds synthetic `0.22*(dist*z1 + (dist²-0.3)*z2)`; `homotopy` blends `0.88*lin + 0.12*tanh(nl)`; `euclidean` multiplies `(uPert - u0)` by `(1 + 0.65*τ²)`. | Replace with faithful in-browser implementations: (a) **Dual-SVD LLA:** exact tangent predictive `h_map + √α J_u δ_row` (no arbitrary `0.42` fudge); (b) **Euclidean Laplace:** true full-space Dual-SVD weight draw `θ = θ₀ + √α [V_r (post_std ⊙ z_row) + σ_prior (z_full - V_r(V_rᵀ z_full))]` pushed through `mlpForward` — naturally producing real off-manifold PDE violation past `τ = 1` without artificial `(1 + 0.65τ²)` inflation; (c) **INSP Laplace:** uses the genuinely INSP-trained weights + null-space shrinkage factor `σ_null = σ_prior / √(1 + λ σ_prior²)`; (d) **Homotopy-MC:** genuine multi-step predictor–corrector Gauss–Newton retraction onto `M_phys` in the browser (using fast finite-difference or closed-form ringdown residual projection + tangent step). |
| **2.5** | `frontend/engine.js` (L212–214) | `if (!m.u0) m.u0 = mlpForward(m, m.theta0, tNorm);` caches `u0` on the model object using only the *first* waveform's `tNorm`. If a subsequent waveform has a different grid/length, `u0` is wrong. | Key the cache by `(N, tNorm[0], tNorm[N-1])` or recompute `u0` per grid signature. |
| **2.6** | `frontend/engine.js` (L184–200) | Projects arbitrary uploaded waveforms onto the GW150914-trained `U_r`, while nonlinear draws perturb `m.theta0` (which is still GW150914, not adapted to the uploaded waveform). | Add a lightweight fast in-browser **last-layer / linear-head MAP adaptation** (or ridge solve in `U_r` + amplitude/phase alignment) so `h_map` and the nonlinear push-forward center cleanly on any uploaded merger waveform (`GW170104`, `GW190521`, custom CSVs). |

---

### Category 3 — Gravitational-Wave Physics & Signal Processing (High)

| # | Location | Current State | Required Fix |
|---|---|---|---|
| **3.1** | `scripts/export_gw_frontend.py` (L359–365) | Gallery cards (`frontend/img/gw1.jpg`–`gw8.jpg`) plot a Gaussian convolution `y_sm` with a fake band `0.65 + 0.18 * |y_sm|` while claiming *"Dual-SVD 95% band"*. | Run the actual trained Dual-SVD BPINN on each of the 8 real LIGO windows to render genuine MAP + Dual-SVD 95% credible bands (and annotate real PPC & SNR). |
| **3.2** | `frontend/index.html` (L874–937) | The `#play` merger simulator uses hardcoded `kappa = 0.78`, synthetic sine-wave drift `0.65*sin(...) + 0.85*u²`, and formula `ppcEuc = 1 + 2.8*τ^3.4` instead of running the actual BPINN engine. | Wire `#play` (debounced) to the real `GWBPINN` Web Worker (or run the exact Dual-SVD + `mlpForward` kernel on the synthesized Kerr waveform) so the interactive playground displays **real** BPINN draws and **real** PDE residual PPCs. |
| **3.3** | `frontend/pipeline.js` (L264–289) | `prepareStrain` only does MAD rescaling (not real PSD whitening or bandpass filtering) and has a comment `// or peak if alignPeak enabled` with no implementation. Raw 4096 Hz GWOSC ASCII/CSV uploads will look dominated by low-frequency seismic noise. | Implement a zero-dependency in-browser **Radix-2 FFT** in `pipeline.js` supporting: (a) optional 35–350 Hz zero-phase frequency-domain bandpass + spectral whitening for raw unwhitened strain (`|strain| < 1e-15`), and (b) peak-envelope alignment (`alignPeak` UI toggle) to center the merger at `t = 0`. |
| **3.4** | `frontend/engine.js` (L88–146, L328–331) | `estimateKerrQNM` uses a coarse 3 Hz DFT + 2-segment RMS ratio, and remnant uncertainties (`mfErr`, `chifErr`) are heuristic formulas (`1.8 / snr * sqrt(alpha)`) instead of propagated from posterior draws. | Refine QNM estimation (parabolic peak interpolation on FFT/DFT + log-envelope linear regression for `τ_QNM` on `h_map`) and compute `(M_f, χ_f)` **across the posterior draws** `draws[k]` so the `(M_f, χ_f)` 1σ ellipses genuinely reflect each method's posterior uncertainty (tight & calibrated for Dual-SVD/Homotopy-MC; blown up for Euclidean past `τ = 1`). |
| **3.5** | `scripts/fetch_ligo_gwosc.py` (L48–59) | `GW170814` description says *"First three-detector BBH observation (Hanford, Livingston, Virgo)"*, yet `detectors` only fetches `["H1", "L1"]`. | Add `"V1"` to `GW170814` (with graceful fallback if GWOSC V1 32s file is unavailable) and optionally include `GW151226` or `GW170817` / published LVK 90% credible intervals for `(M_f, χ_f)` in `catalog.json` for ground-truth comparison. |

---

### Category 4 — Frontend UI/UX & Interactive Features (Medium)

| # | Location | Current State | Required Fix |
|---|---|---|---|
| **4.1** | `frontend/index.html` (L341 vs. L709) | **Duplicate `id="run"`**: used on both `<button id="run">Run BPINN diagnosis</button>` and `<section class="band" id="run">`. | Rename the section to `id="reproduce"` (and update any anchor links/styles). |
| **4.2** | `frontend/evaluate.js` (L287–316) | `engine.js` returns `draws: draws.slice(0, 5)` (5 individual posterior trajectories), but `drawWaveformChart` **never renders them**. | Add a toggleable/subtle overlay of the 5 posterior sample trajectories (`out.draws`) in `drawWaveformChart` so users visually see Euclidean draws oscillating wildly off-manifold while Dual-SVD / Homotopy-MC stay smooth. |
| **4.3** | `frontend/evaluate.js` (L342–362) | `pipeline.js` parses `trueMf` and `trueChif` from `labels.csv`, but `drawRemnantChart` never plots the catalog/ground-truth `(M_f, χ_f)` reference markers! | Plot true/LVK-catalog `(M_f, χ_f)` crosshair markers connected to each inferred ellipse so users can visually verify remnant recovery accuracy. |
| **4.4** | `frontend/evaluate.js` (L411–417) | Moving the `α` slider skips re-evaluation if `st.busy` is true (silently dropping the final slider value) and re-runs all windows sequentially. | Track `pendingAlpha` so the latest slider value always runs once the current pass finishes, or cancel the stale run cleanly via a job generation token without terminating the worker pool. |
| **4.5** | `frontend/index.html` / `frontend/evaluate.js` | Opening `frontend/index.html` directly via `file://` causes `fetch()` and `new Worker('engine.js')` to fail silently or with cryptic CORS errors. | Detect `location.protocol === 'file:'` on load and display a clean dismissible banner with the one-line `python -m http.server 8080 --directory frontend` command. |
| **4.6** | `frontend/index.html` (L441–444) & `evaluate.js` (L420–443) | Export section only supports **Copy to Clipboard** (`cpcsv`, `cpjson`). | Add **Download CSV**, **Download JSON**, and **Download Waveform SVG** buttons alongside clipboard copy. |
| **4.7** | `frontend/index.html` (L403) | `α` slider ranges from `0.25` to `12.0` linearly — once `κ` is fixed to its true value (`κ > 1`, `α* < 1`), a linear `0.25..12.0` slider cannot smoothly resolve `α < α*` (e.g., `α ∈ [10⁻³, 10]`). | Switch the `α` slider to a **logarithmic scale** (e.g., `log10(α) ∈ [-3, 1]` or `α ∈ [0.001, 10.0]` with a visual tick marking `α* = κ⁻²`) so users can sweep smoothly from deep inside the linear regime (`τ ≪ 1`) across `τ = 1` into the nonlinear regime (`τ ≫ 1`). |

---

### Category 5 — Verification, Testing & Audit Pipeline (Medium)

| # | Location | Current State | Required Fix |
|---|---|---|---|
| **5.1** | `experiments/` | No formal GW BPINN experiment script/JSON exists in `experiments/results/` (only `scripts/export_gw_frontend.py`). | Add `experiments/q16_gw_ligo.py` (or have `export_gw_frontend.py` emit `experiments/results/q16_gw_ligo.json`) recording real LIGO GW150914/170104/170814/190521 BPINN metrics (`κ`, `α*`, `null_share`, Dual-SVD vs. INSP vs. Homotopy-MC vs. Euclidean PPC & coverage). |
| **5.2** | `experiments/verify_worklog.py` | Checks 299 core PDE assertions, but **zero** checks for `frontend/` benchmark consistency, model bundle integrity, or GW metrics — contradicting the frontend footer *"All metrics verified by `experiments/verify_worklog.py`"*. | Add a `verify_frontend_and_gw()` section to `experiments/verify_worklog.py` (or `scripts/verify_frontend.py` invoked by it) asserting: (a) `frontend/data/benchmarks.json` matches `experiments/results/*.json` to tolerance, (b) all 8 model bundles decode to exact byte sizes and finite floats, (c) both sample archives unpack cleanly, (d) all `img/` assets exist, and (e) no broken script paths or duplicate IDs in `index.html`. |
| **5.3** | `frontend/` tests | Only `node --check` (syntax) was run; zero functional tests of `engine.js` math, `pipeline.js` parsers/unpackers, or browser UI. | Add `scripts/test_frontend.mjs` (zero-dependency Node test runner) testing: ZIP/TAR.GZ unpacking, CSV/NPY/JSON parsing, FFT whitening, `engine.js` worker inference on real LIGO windows (verifying `Euclidean PPC >> Dual-SVD PPC` past `τ = 1` and `Homotopy-MC PPC ≈ Dual-SVD PPC`), plus a Playwright/headless-browser smoke test checklist. |

---

### Category 6 — Documentation & Repository Consistency (Low)

| # | Location | Current State | Required Fix |
|---|---|---|---|
| **6.1** | `README.md` (L159–160), `ROADMAP.md` (L198) | Still state *"Nothing here is a gravitational-wave result, and nothing here should be described as one."* | Update `README.md` and `ROADMAP.md` to clearly distinguish the **core PDE theory & HMC study (Q1–Q15)** from the **applied Gravitational-Wave LIGO GWOSC BPINN showcase (`q16` + `frontend/`)**, stating exact scope and limitations honestly. |
| **6.2** | `frontend/README.md` | Missing. | Create `frontend/README.md` documenting architecture, local serving, rebuilding models/data, custom LIGO upload formats, and running tests. |

---

## 3. Phased Execution Plan

Execute the phases in order; each phase leaves the repository in a clean, testable state.

### Phase A — Scientific Truth & Benchmark Sync (Fixes 1.1–1.6, 4.1)
**Goal:** Eliminate every hallucinated/stale number, broken path, terminology error, and duplicate HTML ID in `frontend/index.html`.

1. **Create `scripts/sync_frontend_benchmarks.py`:**
   - Reads `experiments/results/q13_hmc_reference.json`, `q14_3d_navier_stokes_500k_v2.json`, `q15_homotopy_baselines.json`, `study_results.json`, and (once built in Phase B) `q16_gw_ligo.json`.
   - Emits `frontend/data/benchmarks.json` with verified metrics for:
     - Multi-Chain HMC Reference (Burgers, Inverse Burgers, Under-determined PDE, Poisson).
     - 508,814-param 3D Navier–Stokes Scalable Laplace comparison (Exact Dual-SVD, Row-Space Subspace, Nyström `k=250/400`, KFAC, Diagonal GGN, Last-Layer) with exact `lla_sd_ratio_vs_exact_lla`, `ppc_mean`, and wall times.
     - `τ(α)` validity-radius sweep cards.
2. **Update `frontend/index.html`:**
   - Load `data/benchmarks.json` dynamically (with inline verified fallback) to populate `#results` tables, `#reality` cards, and `#uda` bars.
   - Fix hero stats (`299 / 299` → updated check count, `508,814` exact Dual-SVD metrics, real measured LIGO coverage).
   - Fix all 3 nonexistent script paths in `#pipeline` (`experiments/core.py`, `experiments/q14_3d_navier_stokes_500k.py`, `experiments/run_study.py`, `experiments/q6_scaling.py`).
   - Rename *"Implicit Null-Space Prior"* → **"Initialisation Null-Space Prior (INSP)"** across `index.html` and `engine.js`.
   - Fix duplicate `id="run"` → rename reproduce `<section>` to `id="reproduce"`.

**Acceptance Criteria:** Every single number displayed in `frontend/index.html` matches `experiments/results/*.json` to 3 significant digits; zero broken repo paths; zero duplicate DOM IDs.

---

### Phase B — True BPINN-NTK GW Modeling & Export (Fixes 2.1–2.3, 3.1, 3.5, 5.1)
**Goal:** Make the exported GW BPINN models and gallery cards 100% mathematically faithful to the BPINN-NTK paper.

1. **Upgrade `scripts/fetch_ligo_gwosc.py`:**
   - Add `V1` detector to `GW170814` (with fallback if unavailable).
   - Store published LVK 90% credible intervals (`mf_err`, `chif_err`) in `data/ligo_gwosc/catalog.json`.
2. **Upgrade `scripts/export_gw_frontend.py`:**
   - Build stacked residual Jacobian `J_res = [J_u / σ_y ; J_phys / σ_r]` (combining strain data and Kerr `(2,2,0)` ringdown ODE residual).
   - Compute exact Dual-SVD of `J_res` (`U_res`, `S_res`, `V_res`) plus `J_u` projection (`U_u`, `S_u`, `V_u`, `J_u_V = J_u @ V_r`) and store `sigma_prior` in the model `.json`.
   - Compute **unclamped** full-space `κ` and `α* = κ⁻²` (sampling both row space `V_r` and null space `I - V_r V_rᵀ`), plus `null_share`.
   - Train a **distinct INSP-regularized BPINN** (`insp_imr`, `insp_qnm`) using the physics-only Jacobian `J_res(θ₀)` at initialization (`λ = 3.0`), matching `experiments/q9_fourier.py`.
   - Evaluate all 4 methods empirically on the bundled LIGO & Kerr suites; write real measured `cov95`, `ppc`, `rmse`, `auc` into `models/*.json` and save `experiments/results/q16_gw_ligo.json`.
   - Update `render_gallery_cards()` to plot **real Dual-SVD BPINN MAP + 95% credible bands** (replacing the Gaussian-convolved heuristic `y_sm` + `0.65 + 0.18|y_sm|`).

**Acceptance Criteria:** `insp_*` weights differ from `dual_svd_*`; `κ > 1` and `α* < 1` reflect genuine null-space curvature; `experiments/results/q16_gw_ligo.json` is generated; gallery cards display real BPINN posteriors.

---

### Phase C — Faithful In-Browser Posterior Engine & Signal Processing (Fixes 2.4–2.6, 3.3–3.4)
**Goal:** Replace every heuristic shortcut in `engine.js` and `pipeline.js` with real BPINN-NTK math and GW signal processing.

1. **Upgrade `frontend/engine.js`:**
   - Fix `m.u0` caching by keying on grid signature `(N, tNorm[0], tNorm[N-1])`.
   - Implement fast in-browser **MAP adaptation** (ridge projection onto `U_r` + optional 5-step last-layer Gauss–Newton alignment) so any uploaded waveform is properly centered.
   - Implement **true full-space Dual-SVD weight sampling** for `euclidean`:
     $$\delta\theta = \sqrt{\alpha}\Big[V_r (\text{post\_std} \odot z_{\text{row}}) + \sigma_{\text{prior}}\,(z_{\text{full}} - V_r(V_r^\top z_{\text{full}}))\Big]$$
     pushed directly through `mlpForward(m, theta0 + dTheta, tNorm)` — removing the artificial `(1 + 0.65 τ²)` multiplier.
   - Implement **true Dual-SVD LLA** without the arbitrary `0.42` fudge factor, using the calibrated observational noise variance `σ_y²`.
   - Implement **true INSP Laplace** using the INSP-trained checkpoint and null-space shrinkage `σ_null = σ_prior / √(1 + λ σ_prior²)`.
   - Implement **true Homotopy-MC retraction** (2–3 step predictor–corrector projecting the nonlinear residual back onto `M_phys` along `J_res` / tangent subspace).
   - Upgrade `estimateKerrQNM` (parabolic FFT peak interpolation + log-envelope decay fit) and propagate all `K` posterior draws through QNM estimation to obtain **true posterior `(M_f, χ_f)` mean and 1σ ellipses**.
2. **Upgrade `frontend/pipeline.js`:**
   - Add a compact, zero-dependency Radix-2 FFT (`fft`/`ifft`) for true browser-side spectral whitening and 35–350 Hz zero-phase bandpass when unwhitened raw strain (`mad < 1e-10`) is uploaded.
   - Implement `alignPeak` in `prepareStrain` (with a UI checkbox in `#evaluate`) to auto-center arbitrary strain windows around the peak envelope.
   - Dynamically populate `MODELS[].cov95` and `MODELS[].kb` from fetched model metadata instead of hardcoded constants.

**Acceptance Criteria:** At `α > α*`, real `mlpForward` full-space Euclidean draws naturally trigger PDE PPC alarms (`PPC >> Dual-SVD`), while Dual-SVD LLA and Homotopy-MC remain on `M_phys` (`PPC ~ 1×`); raw unwhitened GWOSC CSV uploads decode cleanly.

---

### Phase D — Interactive UI/UX Polish & Real Merger Playground (Fixes 3.2, 4.2–4.7)
**Goal:** Connect `#play` to the real engine and close all visualization/usability gaps.

1. **Logarithmic `α` slider with `α*` marker:** Replace linear `0.25..12.0` slider with log-spaced `α ∈ [0.001, 10.0]` and display a live `τ(α) = κ√α` badge + `α*` boundary indicator.
2. **Debounce & cancellation safety:** Queue `pendingAlpha` in `evaluate.js` so rapid slider drags never drop the final state or race with active workers.
3. **Render posterior draws & ground-truth remnant markers:**
   - Overlay `out.draws` (5 faint trajectories, toggleable) inside `drawWaveformChart`.
   - Plot `s.trueMf` / `s.trueChif` reference crosshairs in `drawRemnantChart` with a legend.
4. **Wire `#play` ("A merger you can steer") to the real BPINN kernel:** Run the real Dual-SVD LLA vs. full-space `mlpForward` Euclidean draws on the synthesized Kerr waveform so the playground readout and curves are 100% genuine.
5. **Downloads & `file://` guard:**
   - Add Download `.csv`, Download `.json`, and Download Waveform `.svg` buttons.
   - Add a `file://` protocol notice banner instructing users to run `python -m http.server 8080 --directory frontend`.

**Acceptance Criteria:** Every chart shows real posterior draws and ground truth; `#play` uses real BPINN math; `α` slider smoothly crosses `τ = 1` without race conditions.

---

### Phase E — Automated Testing & Verification Integration (Fixes 5.2–5.3)
**Goal:** Make the footer claim *"All metrics verified"* 100% true and prevent regressions.

1. **Create `scripts/test_frontend.mjs` (Node.js automated test suite):**
   - Loads `frontend/pipeline.js` and `frontend/engine.js` in a minimal Worker harness.
   - Tests `.zip` (`ligo_gwosc_events.zip.b64.txt`) and `.tar.gz` (`kerr_ringdown_suite.tar.gz.b64.txt`) unpacking.
   - Tests CSV, NPY, JSON parsing, FFT whitening, and `alignPeak`.
   - Runs all 8 exported models on `GW150914_H1` and off-source background across `α < α*` and `α > α*`, asserting:
     - All outputs finite, no NaNs.
     - `Euclidean PPC > 2.2 × Dual-SVD PPC` for `α > α*`.
     - `Homotopy-MC PPC < Euclidean PPC` for `α > α*`.
     - `GW ROC-AUC > 0.85` on both bundled archives.
2. **Extend `experiments/verify_worklog.py`:**
   - Add automated checks verifying `frontend/data/benchmarks.json` against `experiments/results/*.json`, `q16_gw_ligo.json` consistency, model bundle byte lengths, sample archives, image assets, and HTML ID uniqueness.
3. **Browser Smoke Test:**
   - Serve `frontend/` locally and verify zero console errors, WebGL rendering, sample archive upload, live `α` sweep, and export buttons in Chrome.

**Acceptance Criteria:** `node scripts/test_frontend.mjs` passes 100%; `python experiments/verify_worklog.py` passes all core + frontend/GW checks.

---

### Phase F — Documentation Reconciliation (Fixes 6.1–6.2)
**Goal:** Align all Markdown documentation with the completed codebase.

1. Update `README.md` and `ROADMAP.md` to document the Gravitational Waves BPINN-NTK showcase (`q16_gw_ligo.py`, `scripts/fetch_ligo_gwosc.py`, `scripts/export_gw_frontend.py`, `frontend/`) while preserving the exact scientific distinction from the core PDE study (`Q1–Q15`).
2. Add `frontend/README.md` covering local launch, custom LIGO data upload formats, architecture overview, and test commands.

---

## 4. Verification Matrix (Definition of Done)

| Check | Command / Verification | Target |
|---|---|---|
| Benchmark data parity | `python scripts/sync_frontend_benchmarks.py --check` | 0 mismatches vs `experiments/results/*.json` |
| GW BPINN export & Q16 | `python scripts/export_gw_frontend.py` | Distinct INSP weights, `κ > 1`, `q16_gw_ligo.json` saved |
| JS syntax & engine tests | `node scripts/test_frontend.mjs` | All unpack, parser, FFT, and posterior assertions pass |
| Full audit suite | `python experiments/verify_worklog.py` | 100% pass (299 core + new GW/frontend checks) |
| Live browser smoke test | `python -m http.server 8080 --directory frontend` | 0 console errors; both sample archives run; `α` sweep crosses `τ = 1` cleanly |
