# Curved-Manifold Uncertainty Quantification in Bayesian Physics-Informed Neural Networks: Formal Geometry, Scalable Dual-SVD Inference, and Applied Gravitational-Wave Diagnostics

**Authors:** Dwanith C J, Aprameya M Y, Abhinav Mallela  
**Affiliation:** R.V. College of Engineering (RVCE), Bengaluru  
**Repository / Branch:** `Apps06/BPINN-NTK` (`frontend-gw-v2`)  
**Audit Status:** 311 / 311 automated mathematical, HMC, Q16 GW, and frontend checks verified (`experiments/verify_worklog.py`); 7 / 7 end-to-end Node.js integration checks passed (`scripts/test_frontend.mjs`).

---

## Abstract (Paper-Draft Ready)

Bayesian Physics-Informed Neural Networks (B-PINNs) promise principled uncertainty quantification (UQ) for partial differential equations (PDEs) and scientific inverse problems, yet practitioners frequently substitute weight-space Laplace approximations or linearized Neural Tangent Kernel (NTK) Gaussian processes without knowing when either faithfully represents the true Bayesian posterior. We show that in a trained B-PINN, the physics-consistent weight set $\mathcal{M}_{\mathrm{phys}} = \{\theta \in \mathbb{R}^P : R(\theta) \approx 0\}$ forms a curved, high-codimension manifold whose tangent space is the numerical null space $\ker(J_{\mathrm{res}})$ of the stacked PDE/data residual Jacobian—carrying **81%–99.7%** of nonlinear function variance across 1D/2D/3D PDEs and gravitational-wave strain models.

We prove three formal results: (i) **Lemma 1**, the exact equivalence between Linearized Laplace (LLA) and prior-scaled NTK Gaussian process regression (verified numerically to $1.13 \times 10^{-11}$); (ii) **Theorem 1 (Continuum Null-Space Blindness)**, proving that *no* conventional first-order Gaussian function-space prior ($L^2$, Sobolev $H^1$, $H^2$) can constrain $\ker(J_{\mathrm{res}})$ on well-posed PDEs (confirmed by measured null energies of $10^{-22}\text{–}10^{-16}$); and (iii) **Theorem 2**, proving that Euclidean weight-space Laplace violates the linearized regime with a universal nonlinearity index $\tau(\alpha) = \kappa\sqrt{\alpha}$ (validity radius $\alpha^* = \kappa^{-2}$) whose sloppy, geometrically decaying residual spectrum forces a strictly sub-quadratic prior-scaling exponent $\gamma_\sigma < 2$ (empirically $\gamma_\sigma = 1.864 \pm 0.026$ across 145 controlled runs, $p = 2.5 \times 10^{-5}$ against exact $2$, and $\alpha^* \propto \sigma_{\mathrm{prior}}^{-4.05 \pm 0.04}$).

Benchmarking against converged multi-chain Hamiltonian Monte Carlo (HMC, 0 divergences, $\hat{R} \le 1.026$) across five PDE regimes—including nonlinear viscous Burgers and inverse viscosity discovery—reveals a decisive regime separation: Euclidean weight-space Laplace steps tangentially off $\mathcal{M}_{\mathrm{phys}}$, inflating predictive standard deviation by **47–91×** (or **128–2,269×** for indefinite exact Hessians) and PDE residuals by **66–189×**, whereas **Exact Dual-SVD LLA** matches HMC within **1–9%** on determined/data-pinned PDEs, and **Homotopy-MC** manifold retraction outperforms LLA on genuinely under-determined PDEs (covariance error **0.384** vs. LLA **0.595**), while beating 5-PINN Deep Ensembles and Mean-Field VI. Leveraging the $M \times M$ Dual-SVD formulation, we scale exact Generalized Gauss–Newton (GGN) Laplace to a **508,814-parameter 3D incompressible Navier–Stokes B-PINN** ($M = 1,200$, Dual-SVD self-test error $6.54 \times 10^{-12}$), exposing severe calibration distortions in Diagonal GGN (**38.58×** std inflation), KFAC (**2.13×**), and Last-Layer Laplace (**0.49×**). Finally, we deploy an applied **Gravitational-Wave BPINN-NTK** pipeline and zero-build browser observatory on real 4096 Hz LIGO/Virgo GWOSC open strain (`GW150914`, `GW170104`, `GW170814` H1/L1/V1, `GW190521`) and Kerr $(2,2,0)$ ringdown waveforms, demonstrating oracle-free PDE residual posterior predictive checks (PPC), Initialisation Null-Space Prior (INSP) validity expansion (**6.9×–9.5×**), and real-time Web Worker inference (**0.889** real LIGO/Virgo detection ROC-AUC; **19.5×** Euclidean off-manifold PPC alarm vs. **1.03×** Dual-SVD/Homotopy-MC).

---

## 1. Problem Statement

Physics-Informed Neural Networks (PINNs) embed governing physical laws $\mathcal{P}[u] = f$ directly into neural network loss functions, enabling mesh-free forward solving and inverse parameter discovery from sparse, noisy measurements. However, deterministic PINNs output only point estimates and fail silently under sparse observations, measurement noise, missing boundary conditions, or out-of-distribution glitches.

Extending PINNs to **Bayesian PINNs (B-PINNs)** places a prior $p(\theta)$ over network weights $\theta \in \mathbb{R}^P$ and defines a posterior $p(\theta \mid \mathcal{D}, \mathcal{P}) \propto \exp(-\frac{1}{2}\|R(\theta)\|_2^2)\,p(\theta)$, where $R(\theta) \in \mathbb{R}^M$ stacks data, boundary, and PDE collocation residuals. Exact posterior sampling via Hamiltonian Monte Carlo (HMC) is computationally prohibitive for large networks ($P \sim 10^4\text{–}10^6$). Consequently, practitioners rely on **Laplace / NTK approximations** around the MAP solution $\theta^*$, which raise four unresolved questions at the core of this project:

1. **Failure of Euclidean Weight-Space Laplace:** Why do Gaussian draws $\theta = \theta^* + \delta$ from the GGN/Hessian Laplace covariance produce catastrophic PDE residual violations (**10–100,000×** nominal noise) and **47–607×** wider function predictions than Linearized Laplace (LLA) even when the MAP network fits the PDE to $10^{-3}$?
2. **True Posterior Alignment:** When LLA and nonlinear weight-space Laplace disagree by orders of magnitude, *which one agrees with the true Bayesian posterior (HMC)*, and under what physical conditions does LLA itself fail?
3. **Prior Repair & Scalability:** Can conventional Gaussian function-space priors ($L^2$, $H^1$) fix the off-manifold failure, how can exact GGN Laplace scale past $P > 500{,}000$ parameters without forming $P \times P$ Hessians, and how can finite-step weight draws be retracted back onto $\mathcal{M}_{\mathrm{phys}}$?
4. **Applied Real-Time Scientific Deployment:** Can these curved-manifold UQ diagnostics (Dual-SVD LLA, Homotopy-MC, INSP, and oracle-free PDE residual PPC) be transferred to real noisy observational time-series—specifically LIGO/Virgo gravitational-wave strain governed by the Kerr $(2,2,0)$ black-hole ringdown ODE—and executed transparently in-browser with zero server uploads?

---

## 2. Real-World Significance

Reliable, physics-consistent uncertainty quantification is foundational across high-stakes scientific and engineering domains:

- **Gravitational-Wave Astrophysics (LIGO / Virgo / KAGRA):** Detecting binary black hole (BBH) mergers and inferring remnant mass $M_f$ and dimensionless spin $\chi_f$ from noisy interferometer strain requires distinguishing true general-relativistic ringdown signals from non-Gaussian instrumental transients ("blip" / "koi-fish" glitches). Overconfident UQ causes false certainty in cosmological tests of General Relativity (No-Hair Theorem), whereas uncalibrated off-manifold sampling produces physically meaningless waveforms violating the Teukolsky/Regge–Wheeler damped-wave operator. An **oracle-free PDE residual PPC** flags both posterior failure and non-physical glitches without requiring ground-truth waveforms.
- **Computational Fluid Dynamics & Inverse Parameter Discovery:** In aerodynamics, biomedical hemodynamics, and climate modeling (governed by 3D Navier–Stokes and nonlinear Burgers equations), neural surrogates exceed $5 \times 10^5$ parameters. Standard scalable approximations (Diagonal Laplace, KFAC, Last-Layer Laplace) silently mis-estimate epistemic uncertainty by **0.49× to 38.6×**, risking catastrophic miscalibration in safety-critical digital twins and inverse viscosity/material discovery.
- **Accessible, Privacy-Preserving Scientific Computing:** Running verified, low-rank Dual-SVD BPINN posteriors directly inside browser Web Workers (`~373 KB` per model, zero bytes uploaded) demonstrates that rigorous curved-manifold UQ can be democratized for interactive inspection, education, and observatory triage without cloud GPU clusters.

---

## 3. Literature Review & Review of Existing Work

Our research bridges six interconnected areas of scientific machine learning, Bayesian deep learning, and gravitational-wave data analysis:

### 3.1 Physics-Informed Neural Networks & Spectral Bias
- **Raissi, Perdikaris & Karniadakis (2019)** introduced PINNs, embedding PDE residuals into neural network loss functions via automatic differentiation.
- **Wang, Teng & Perdikaris (2021)** and **Wang, Yu & Perdikaris (2022)** analyzed PINN training pathologies through the Neural Tangent Kernel (NTK), showing severe spectral bias toward low-frequency modes.
- **Tancik et al. (2020)** introduced random/deterministic Fourier feature embeddings $\gamma(x) = [\sin(\pi f x), \cos(\pi f x)]$ to overcome spectral bias—a key enabler for fitting 40–280 Hz LIGO gravitational-wave chirps and high-frequency PDEs.

### 3.2 Bayesian PINNs & Approximate Inference
- **Yang, Meng & Karniadakis (2021)** formulated **B-PINNs**, comparing Hamiltonian Monte Carlo (HMC) and Mean-Field Variational Inference (MFVI) on noisy forward and inverse PDEs, noting HMC's accuracy and MFVI's tendency to miscalibrate uncertainty.
- **Psaros et al. (2023)** surveyed UQ methods in scientific machine learning (HMC, Deep Ensembles, MC Dropout, VI, Laplace), identifying scalability and calibration under sparse physics constraints as open grand challenges.
- **Lakshminarayanan, Pritzel & Blundell (2017)** proposed Deep Ensembles as a strong practical baseline, while **Blundell et al. (2015)** popularized Bayes-by-Backprop (MFVI). However, on well-posed PDEs where all ensemble members converge to the same narrow basin, Deep Ensembles severely under-cover epistemic uncertainty (confirmed empirically in our Q15 benchmarks).

### 3.3 Laplace Approximation, GGN & Linearized NTK-GP Equivalence
- **MacKay (1992)** established the evidence framework and Laplace approximation for neural networks; **Ritter, Botev & Barber (2018)** introduced Kronecker-Factored Laplace (KFAC) for scalable curvature.
- **Khan et al. (2019)** and **Immer, Korzepa & Bauer (2021)** showed that **Linearized Laplace (LLA)**—replacing the nonlinear network with its first-order Taylor expansion $f_{\mathrm{lin}}(\theta) = f(\theta^*) + J_u(\theta - \theta^*)$—resolves the catastrophic underfitting of sampled weight-space Laplace on image/regression tasks and induces a Gaussian process with the finite-width NTK (**Jacot et al., 2018**).
- **Daxberger et al. (2021)** (`laplace-redux`) unified last-layer, diagonal, KFAC, and subnetwork Laplace methods, while **Antorán et al. (2022)** and **Roy et al. (2024)** explored subspace and manifold-aware sampling.
- **Crucial Limitation in Prior Work:** Prior LLA analyses focused on unconstrained classification/regression where residuals do not define a high-codimension differential-operator constraint manifold $\mathcal{M}_{\mathrm{phys}}$. They neither proved continuum null-space blindness for Sobolev function-space priors nor separated LLA's behavior across determined vs. under-determined PDE regimes against multi-chain HMC.

### 3.4 Sloppy Models & Geometric Parameter Manifolds
- **Transtrum, Machta & Sethna (2010, 2015)** demonstrated that multiparameter physical models universally exhibit "sloppy" sensitivity spectra with geometrically decaying singular values, creating long, curved "ribbons" (manifolds) of indistinguishable parameter combinations.
- Our work rigorously connects sloppy-model geometry to B-PINN Jacobians $J_{\mathrm{res}}$ and proves analytically (**Theorem 2**) how a geometrically decaying spectrum $s_i = s_0 \rho^{i-1}$ forces the prior-scaling law $\kappa \propto \sigma_{\mathrm{prior}}^{\gamma_\sigma}$ to be strictly sub-quadratic ($\gamma_\sigma < 2$).

### 3.5 Scalable Low-Rank Factorization
- **Halko, Martinsson & Tropp (2011)** established randomized SVD and Nyström low-rank matrix approximations.
- Applying the matrix push-through identity to $J_{\mathrm{res}} \in \mathbb{R}^{M \times P}$ when $M \ll P$ (e.g., $M = 1{,}200, P = 508{,}814$) reduces exact GGN factorization from $\mathcal{O}(P^3)$ ($\sim 10^{17}$ ops, infeasible) to $\mathcal{O}(M^2 P)$ ($\sim 72$ s on CPU) with zero approximation error ($6.54 \times 10^{-12}$).

### 3.6 Gravitational-Wave Data Analysis & Black-Hole Ringdown Physics
- **Abbott et al. / LIGO–Virgo Collaboration (2016, 2019, 2020, 2021)** published the first direct BBH detection (`GW150914`), the first 3-detector H1/L1/V1 event (`GW170814`), the intermediate-mass merger (`GW190521`), and public 4096 Hz open strain via the **Gravitational Wave Open Science Center (GWOSC)**.
- **Berti, Cardoso & Will (2006)** derived high-accuracy analytic fitting formulae linking Kerr remnant mass $M_f$ and dimensionless spin $\chi_f$ to the fundamental $(l=2, m=2, n=0)$ quasinormal mode (QNM) frequency $f_{\mathrm{QNM}}$ and damping time $\tau_{\mathrm{QNM}}$.

---

## 4. Gap Identification

Synthesizing the literature review against practical B-PINN deployment exposes **six critical gaps**:

| Gap ID | Identified Gap in Existing Work | How This Project Addresses It |
|---|---|---|
| **G1** | **Conflation of LLA–NTK equivalence with posterior validity:** Many works present "BPINN $\leftrightarrow$ NTK-GP" as a contribution without quantifying when the tangent approximation actually holds. | Explicitly treats Lemma 1 as a baseline identity and introduces a scale-free diagnostic $\tau(\alpha) = \kappa\sqrt{\alpha}$ + validity radius $\alpha^* = \kappa^{-2}$, proving fit and validity regimes are disjoint for Euclidean weight-space Laplace. |
| **G2** | **No formal explanation for why function-space priors fail on B-PINNs:** Practitioners assume $L^2$/$H^1$ smoothness priors regularize unconstrained weights. | Proves **Theorem 1 (Continuum Null-Space Blindness)** showing $\operatorname{row}(\mathcal{J}_{\mathcal{D}u}) \subseteq \operatorname{row}(\mathcal{J}_{\mathrm{res}})$, confirmed to $10^{-22}\text{–}10^{-16}$, and introduces the data-independent **INSP** diagnostic prior. |
| **G3** | **Unexplained sub-quadratic prior scaling & missing HMC adjudication:** No prior work resolved whether LLA or nonlinear Laplace matches true HMC across determined, nonlinear, inverse, and under-determined PDEs. | Proves **Theorem 2** explaining $\gamma_\sigma = 1.864 < 2$ via sloppy spectra, and runs converged multi-chain HMC ($\hat{R} \le 1.026$, 0 divergences) across 5 PDE regimes, exposing LLA's exact failure mode on under-determined PDEs. |
| **G4** | **Off-manifold failure of finite-step nonlinear sampling:** Single-step retraction and Euclidean Laplace diverge on nonlinear PDEs (Burgers), while HMC is too slow. | Develops **Homotopy-MC** predictor–corrector manifold retraction, reducing covariance error $>50\times$ vs. Single-MC on Burgers and beating LLA on under-determined PDEs (`0.384` vs `0.595`). |
| **G5** | **Unverified scalability of Laplace approximations past 500k parameters:** Diagonal GGN, KFAC, and Last-Layer Laplace are routinely assumed accurate on large 3D PDE networks without exact GGN comparison. | Benchmarks **Exact $M \times M$ Dual-SVD** vs. Nyström, Row-Space, KFAC, Diagonal GGN, and Last-Layer on a **508,814-parameter 3D Navier–Stokes B-PINN**, uncovering Diagonal's 38.6× inflation and KFAC's 2.13× error. |
| **G6** | **Lack of reproducible, real-data interactive UQ tooling for gravitational-wave strain:** Existing GW inference tools require heavy server pipelines and rarely expose off-manifold B-PINN diagnostics interactively. | Builds an end-to-end real 4096 Hz LIGO/Virgo GWOSC pipeline (`Q16`), trains band-matched 40–280 Hz Base & INSP B-PINNs, and deploys a zero-build browser Web Worker observatory with live $\alpha$-sweeps and automated parity audits. |

---

## 5. Selection of Models, Architectures & Techniques

| Component | Selected Design | Justification & Trade-Offs |
|---|---|---|
| **Core PDE Neural Architecture** | 2-hidden-layer `tanh` MLP (widths 8–64 in 1D/2D; 4-layer widths 32–410 in 3D NS) & Fourier-feature MLP (`q4_fourier`, `q9_fourier`) | $C^\infty$-smooth activation ensures exact, non-vanishing 2nd/3rd-order derivatives ($u'', \Delta u$, Hessian $H_a$) required by PDE operators and second-order push-forward theory. |
| **GW B-PINN Architecture** | 2-hidden-layer `tanh` Fourier-MLP (`n_freq = 16`, $f \in [8, 56] \equiv 40\text{–}280\text{ Hz}$, width 32, $P = 2{,}145$) | Standard low-frequency bases (`freqs = 1..8`, 5–40 Hz) attenuate real BBH chirps; band-matching to 40–280 Hz cuts GW150914 fit RMSE from `1.169` to `0.822` and aligns with LIGO's peak sensitivity bucket. |
| **Optimization** | Adam + L-BFGS / pure L-BFGS-B with analytic reverse-mode adjoints | L-BFGS achieves $10^{-4}\text{–}10^{-3}$ PDE residuals orders of magnitude faster than Adam alone; pure float64 NumPy/SciPy analytic derivatives eliminate PyTorch runtime lock-in for GW export (`err < 5e-10`). |
| **Posterior Methods Compared** | (1) **Multi-chain NUTS/HMC** (gold standard), (2) **Exact Dual-SVD LLA**, (3) **Homotopy-MC**, (4) **INSP Laplace**, (5) **Euclidean Weight-Space Laplace**, (6) **5-PINN Deep Ensembles**, (7) **MFVI**, (8) **KFAC / Diagonal / Last-Layer / Nyström** | Covers the complete spectrum from gold-standard MCMC to scalable deterministic/sampling approximations and industry baselines. |
| **Oracle-Free Diagnostic** | PDE Residual Posterior Predictive Check ($\text{PPC} = \mathbb{E}[\chi^2/\text{dof}]$) & Nonlinearity Index $\tau(\alpha)$ | Requires zero ground truth; lights up immediately when draws leave $\mathcal{M}_{\mathrm{phys}}$ or encounter non-physical detector glitches. |
| **Frontend Architecture** | Zero-build Vanilla HTML5 / CSS3 / ES6 + WebGL + Web Workers + Radix-2 FFT | Eliminates bundler fragility and server costs; guarantees **0 bytes uploaded** for sensitive/custom strain data while delivering smooth 60 FPS WebGL visuals and parallel worker inference. |

---

## 6. Datasets, Benchmarks & Tools Used

### 6.1 Synthetic & Theoretical PDE Benchmark Suite (`Q1–Q15`)
1. **1D Linear Poisson:** $-u''(x) = f(x)$ on $[0, 1]$, Dirichlet BCs, spatial frequencies $k \in \{1, 2, 4, 8, 16\}$, collocation $N_{\mathrm{int}} \in \{60, 120, 240, 300\}$, noise $\sigma_y \in \{0.001, 0.01, 0.1\}$.
2. **Ill-Posed & Under-Determined 1D Poisson (`Q13`, `Q15`):** Partial boundary conditions (`illposed`) and missing right boundary with zero interior observations (`underdet`), where $\ker(\mathcal{L}_{u^*}, \mathcal{B}'_{u^*})$ is nontrivial.
3. **2D Linear Poisson (`Q11`, `Q9-2D`):** $-\Delta u(x,y) = f(x,y)$ on $[0,1]^2$, modes $k \in \{1, 2, 4\}$, collocation grids $16^2, 20^2, 24^2$.
4. **1D Nonlinear Viscous Burgers (`Q12`, `Q13`, `Q15`):** $-\nu u'' + u u' = f$ with $\nu = 0.05$, testing nonlinear differential operator curvature and indefinite exact Hessians.
5. **Inverse Burgers Viscosity Discovery (`Q15`):** Joint posterior inference over network weights $\theta$ *and* unknown physical viscosity $\nu$ (true $\nu = 0.05$) from noisy solution measurements.
6. **3D Incompressible Navier–Stokes (`Q14` v1 & v2):** 4-output vector field $(u, v, w, p)$ on $[0,1]^3$ with continuity $\nabla \cdot \mathbf{u} = 0$ and 3D momentum residuals, widths $32, 128, 256, 410$ ($P = 3{,}428$ up to **$P = 508{,}814$** parameters; $M = 840$ and $M = 1{,}200$ constraints).

### 6.2 Real Gravitational-Wave Open Data & Kerr Suite (`Q16`)
1. **Real LIGO/Virgo GWOSC Open Strain (`data/ligo_gwosc/`):** 32-second, **4096 Hz** HDF5 open strain segments downloaded directly via the official GWOSC Event API (`scripts/fetch_ligo_gwosc.py`), Welch-PSD whitened, 4th-order zero-phase Butterworth bandpassed, and MAD-normalized to unit noise variance ($\sigma_y = 1.0$):
   - **`GW150914`** (H1, L1; $M_f = 63.1 \pm 3.3\,M_\odot$, $\chi_f = 0.69 \pm 0.05$, SNR $24.4$, 440 Mpc, 35–350 Hz)
   - **`GW170104`** (H1, L1; $M_f = 49.1 \pm 4.1\,M_\odot$, $\chi_f = 0.66 \pm 0.08$, SNR $13.8$, 960 Mpc, 35–350 Hz)
   - **`GW170814`** (H1, L1, **Virgo V1**; $M_f = 53.2 \pm 2.8\,M_\odot$, $\chi_f = 0.72 \pm 0.06$, SNR $17.7$, 580 Mpc, 35–350 Hz)
   - **`GW190521`** (H1, L1; $M_f = 142.0 \pm 22.0\,M_\odot$, $\chi_f = 0.72 \pm 0.10$, SNR $14.3$, 3920 Mpc, 22–220 Hz)
   - **9 Real Off-Source Controls:** Extracted 8.5 s pre-merger from the identical detector streams (`18` total real detector windows bundled in `frontend/samples/ligo_gwosc_events.zip.b64.txt`).
2. **Kerr $(2,2,0)$ Ringdown & Glitch Suite (`kerr_ringdown_suite.tar.gz.b64.txt`):** 24 labelled 256-sample waveforms spanning 16 physical Kerr $(2,2,0)$ merger-ringdowns ($M_f \in [38, 138]\,M_\odot$, $\chi_f \in [0.50, 0.92]$, SNR $11\text{–}32$) and 8 non-physical unipolar blip/koi-fish transients.

### 6.3 Software & Computational Tools
- **Core Research Runtime:** Python 3.13.6 / 3.12.7, PyTorch 2.8.0 (CPU, `float64`), NumPy 1.26/2.2, SciPy 1.13 (`L-BFGS-B`, `scipy.signal.welch`, `sosfiltfilt`, `stft`), Matplotlib 3.9/3.10, `h5py`, `requests`.
- **Browser Observatory & Testing:** HTML5, CSS3, Vanilla ES6 JavaScript, WebGL 1.0 (GLSL fragment shaders), HTML5 Canvas 2D + SVG, Web Workers, native `DecompressionStream` (`.zip`/`.tar.gz`), Node.js v24.11.0 (zero-dependency `vm` integration test harness).

---

## 7. Methodology & Formal Theory

### 7.1 B-PINN Formulation & Stacked Residual Jacobian
Given a $C^2$-smooth network $u_\theta : \Omega \to \mathbb{R}^d$ with parameters $\theta \in \mathbb{R}^P$, we stack normalized data, boundary, and PDE residuals into $R(\theta) \in \mathbb{R}^M$:
$$R(\theta) = \begin{bmatrix} (u_\theta(X_{\mathrm{data}}) - y)/\sigma_y \\ (\mathcal{P}[u_\theta](X_{\mathrm{int}}) - f)/\sigma_{\mathrm{pde}} \\ (\mathcal{B}[u_\theta](X_{\mathrm{bc}}) - g)/\sigma_{\mathrm{bc}} \end{bmatrix}, \qquad J_{\mathrm{res}} = \left.\frac{\partial R}{\partial \theta}\right|_{\theta^*} \in \mathbb{R}^{M \times P}.$$
Under an isotropic Gaussian weight prior $\theta \sim \mathcal{N}(0, \sigma_p^2 I_P)$, the Generalized Gauss–Newton (GGN) Laplace posterior covariance is
$$\Sigma = \big(J_{\mathrm{res}}^\top J_{\mathrm{res}} + \sigma_p^{-2} I_P\big)^{-1}.$$

### 7.2 Three Formal Theoretical Results (`THEORY.md`)

1. **Lemma 1 (Exact LLA–NTK GP Equivalence):**  
   Let $\tilde{J}_{\mathrm{res}} = J_{\mathrm{res}}\Lambda_0^{-1/2}$ and $\tilde{J}_u = J_u\Lambda_0^{-1/2}$ for prior precision $\Lambda_0 \succ 0$. By the matrix push-through identity, the Linearized Laplace predictive covariance equals exact Gaussian Process regression with the prior-scaled empirical NTK:
   $$K_{\mathrm{LLA}} = J_u \Sigma J_u^\top = \tilde{J}_u\tilde{J}_u^\top - \tilde{J}_u\tilde{J}_{\mathrm{res}}^\top\big(\tilde{J}_{\mathrm{res}}\tilde{J}_{\mathrm{res}}^\top + I_M\big)^{-1}\tilde{J}_{\mathrm{res}}\tilde{J}_u^\top.$$
   *Significance:* This is a textbook algebraic identity (verified to relative Frobenius error $1.13 \times 10^{-11}$), not a research contribution; the true scientific question is when the linearization around $\theta^*$ represents the actual B-PINN posterior.

2. **Theorem 1 (Continuum Null-Space Blindness of First-Order Function-Space Priors):**  
   Suppose the Fréchet-linearized BVP $(\mathcal{L}_{u^*}, \mathcal{B}'_{u^*})$ satisfies the a priori stability bound $\|\delta u\|_{H^k(\Omega)} \le C(\|\mathcal{L}_{u^*}[\delta u]\|_{L^2(\Omega)} + \|\mathcal{B}'_{u^*}[\delta u]\|_{H^{k-1/2}(\partial\Omega)})$. Then in the continuum collocation limit, every $v \in \ker(\mathcal{J}_{\mathrm{res}})$ satisfies $\delta u_v \equiv 0$ in $H^k(\Omega)$. Consequently, for *any* bounded differential operator $\mathcal{D}$ of order $\le k$ ($u, \nabla u, \Delta u$) with Gaussian function-space precision $Q_{\mathcal{D}} = \int_\Omega J_{\mathcal{D}u}^\top J_{\mathcal{D}u}\,dx$:
   $$v^\top Q_{\mathcal{D}} v = 0 \quad \forall v \in \ker(\mathcal{J}_{\mathrm{res}}), \qquad P_{\mathrm{null}}\big(J_{\mathrm{res}}^\top J_{\mathrm{res}} + \lambda Q_{\mathcal{D}} + \sigma_p^{-2}I_P\big)^{-1}P_{\mathrm{null}} = \sigma_p^2 P_{\mathrm{null}}.$$
   *Significance:* Adding an $L^2$ or Sobolev $H^1$ function-space prior cannot constrain the null space that causes off-manifold breakdown. Conversely, when boundary conditions are missing (`underdet`), the stability bound fails and $J_u$ leaks into $\ker(J_{\mathrm{res}})$, explaining why LLA breaks down precisely on under-determined PDEs.

3. **Theorem 2 (Curved-Manifold Law $\tau(\alpha)=\kappa\sqrt{\alpha}$ & Sub-Quadratic Sloppy Scaling $\gamma_\sigma < 2$):**  
   Define the scale-free nonlinearity index for $\delta = \sqrt{\alpha}\,\xi$, $\xi \sim \mathcal{N}(0, \Sigma)$:
   $$\tau(\alpha) = \frac{\mathbb{E}\|f(\theta^* + \delta) - f(\theta^*) - J_u\delta\|_2}{\mathbb{E}\|J_u\delta\|_2}.$$
   - **Universal $\sqrt{\alpha}$ law:** By Taylor's theorem, $\tau(\alpha) = \kappa\sqrt{\alpha} + \mathcal{O}(\alpha)$, defining validity radius $\alpha^* = \kappa^{-2}$; a $k$-th order push-forward obeys $\tau_k(\alpha) = \kappa_k\alpha^{k/2}$.
   - **Hard spectral cliff $\implies \gamma_\sigma = 2$:** If $J_{\mathrm{res}}$ had a sharp rank cutoff $r$, $\Sigma_{\mathrm{row}} = \Theta(1)$ and $\Sigma_{\mathrm{null}} = \Theta(\sigma_p^2)$, yielding exact $\kappa \propto \sigma_p^2$ and $\alpha^* \propto \sigma_p^{-4}$.
   - **Sloppy spectrum $\implies \gamma_\sigma < 2$:** Under a geometrically decaying spectrum $s_i = s_0 \rho^{i-1}$, increasing $\sigma_p$ shifts the crossover index $i^*(\sigma_p) = 1 + \frac{\log(s_0\sigma_p)}{|\log\rho|}$ upward, simultaneously increasing the denominator RMS by $\eta_{\mathrm{den}} > 0$ and reducing the prior-dominated tail dimension by $\eta_{\mathrm{num}} > 0$:
     $$\gamma_\sigma(\sigma_p) := \frac{d\log\kappa}{d\log\sigma_p} = 2 - \eta_{\mathrm{den}}(\sigma_p) - \eta_{\mathrm{num}}(\sigma_p) < 2.$$

### 7.3 Exact $M \times M$ Dual-SVD & Full-Space Sampling Identity
For overparameterized networks ($M \ll P$, e.g., $M = 1{,}200, P = 508{,}814$ or $M = 384, P = 2{,}145$), we never form the $P \times P$ Hessian. Taking the thin SVD $J_{\mathrm{res}} = U_{\mathrm{res}}\operatorname{diag}(S)V_r^\top$ via the $M \times M$ Gram matrix $G = J_{\mathrm{res}}J_{\mathrm{res}}^\top$ yields:
- **Exact LLA predictive covariance:** $\Phi_r = J_u V_r$, $\text{post\_std}_i = (S_i^2 + \sigma_p^{-2})^{-1/2}$, $K_{\mathrm{LLA}} = \Phi_r \operatorname{diag}(\text{post\_std}^2)\Phi_r^\top + \sigma_p^2 J_u (I - V_r V_r^\top) J_u^\top$.
- **Exact full-space $\mathcal{N}(0, \Sigma)$ weight sampling in $\mathcal{O}(rP)$:**
  $$\delta\theta = V_r\big(\text{post\_std} \odot z_{\mathrm{row}}\big) + \sigma_{\mathrm{null}}\Big(z_{\mathrm{full}} - V_r(V_r^\top z_{\mathrm{full}})\Big), \quad z_{\mathrm{row}} \sim \mathcal{N}(0, I_r),\; z_{\mathrm{full}} \sim \mathcal{N}(0, I_P).$$
- **Randomized Nyström Dual-SVD:** Replaces the $M \times M$ eigendecomposition with a sketch of rank $k \ll M$ via $k$ matrix-vector products, accelerating high-$M$ grids.

### 7.4 Null-Space Repair & Manifold Retraction Algorithms
- **Initialisation Null-Space Prior (INSP):** Strictly data-independent. At random initialization $\theta_0$, compute the physics-only residual Jacobian $J_{\mathrm{phys}}(\theta_0)$, extract its null projector $P_{\mathrm{null},0} = I - V_0 V_0^\top$, and place penalty $\frac{\lambda_{\mathrm{insp}}}{2}\|P_{\mathrm{null},0}(\theta - \theta_0)\|_2^2$ on top of $\lambda_0 I$. Because $\operatorname{null}(J_{\mathrm{phys}}(\theta_0))$ overlaps $\operatorname{null}(J_{\mathrm{res}}(\theta^*))$ by **87%–97.5%**, INSP directly shrinks $\sigma_{\mathrm{null}} = (\lambda_0 + \lambda_{\mathrm{insp}})^{-1/2}$, cutting $\kappa$ and expanding $\alpha^*$ at a controlled fit-accuracy tradeoff.
- **Homotopy-MC Predictor–Corrector Retraction:** Instead of taking a single large Euclidean tangent jump off $\mathcal{M}_{\mathrm{phys}}$, Homotopy-MC advances from $t=0$ to $t=1$ in Predictor–Corrector steps along the homotopy path, applying damped Gauss–Newton projections back onto $\{R(\theta) = R_{\mathrm{target}}\}$ so finite-step draws stay on the curved physics manifold even when $\tau(\alpha) \gg 1$.

### 7.5 Applied Gravitational-Wave BPINN-NTK & Kerr $(2,2,0)$ Physics
For real LIGO/Virgo whitened strain $h(t)$ over $t_{\mathrm{rel}} \in [-0.10, +0.10]\text{ s}$, post-merger ringdown obeys the damped Kerr $(2,2,0)$ Regge–Wheeler ODE:
$$\mathcal{R}_{\mathrm{Kerr}}[h](t) = \frac{h''(t) + 2\gamma h'(t) + (\omega^2 + \gamma^2)h(t)}{\max(\omega^2, 1)} = 0 \quad (t \ge 0),$$
where $\omega = 2\pi f_{\mathrm{QNM}}$ and $\gamma = 1/\tau_{\mathrm{QNM}}$ map bijectively to remnant mass and spin $(M_f, \chi_f)$ via Berti–Cardoso–Will (2006):
$$\Omega(\chi_f) = 1.5251 - 1.1568(1 - \chi_f)^{0.1292}, \qquad Q(\chi_f) = 0.7000 + 1.4187(1 - \chi_f)^{-0.4990},$$
$$f_{\mathrm{QNM}} = \frac{\Omega(\chi_f)\,c^3}{2\pi G M_f}, \qquad \tau_{\mathrm{QNM}} = \frac{Q(\chi_f)}{\pi f_{\mathrm{QNM}}}.$$
We train band-matched 40–280 Hz Fourier-MLP B-PINNs (`Base` and distinct `INSP`) using exact analytic reverse-mode derivatives (`u, u', u''` and stacked $J_{\mathrm{res}} = [J_u / \sigma_y; J_{\mathrm{phys}} / \sigma_r]$ with unit-variance $\sigma_y = 1.0$). For detection and glitch vetting, we combine five physical observables into a unified score: coherent merger energy, temporal burst concentration, pre-merger inspiral ramp ratio, closed-form Kerr damped-sinusoid $R^2$ on $h_{\mathrm{map}}$, and a quadrupole zero-mean symmetry veto on observed strain $y$ that rejects unipolar blip glitches.

---

## 8. Prototype Development & System Architecture

The repository is organized as a unified, fully reproducible research-to-application pipeline:

```mermaid
flowchart LR
    A["GWOSC 4096 Hz HDF5<br/>H1 · L1 · Virgo V1"] --> B["scripts/fetch_ligo_gwosc.py<br/>Welch PSD Whiten + Bandpass"]
    B --> C["scripts/export_gw_frontend.py<br/>Analytic Fourier-MLP Base & INSP<br/>Stacked J_res Dual-SVD"]
    D["experiments/ Q1-Q15<br/>PyTorch float64 + Multi-Chain HMC<br/>508k 3D Navier-Stokes"] --> E["experiments/results/*.json"]
    C --> E
    C --> F["frontend/models/*.json + .b64.txt<br/>frontend/samples/*.b64.txt<br/>frontend/img/gw1..8.jpg"]
    E --> G["scripts/sync_frontend_benchmarks.py<br/>frontend/data/benchmarks.json"]
    F --> H["Zero-Build Browser Observatory<br/>index.html + pipeline.js + evaluate.js"]
    G --> H
    H --> I["Web Worker Pool (engine.js)<br/>Dual-SVD · Homotopy-MC · INSP · Euclidean<br/>Live SVG Charts + WebGL Merger Lab"]
    E --> J["verify_worklog.py (311/311)<br/>test_frontend.mjs (7/7)"]
```

### Key Engineering Components
1. **Core Research Suite (`experiments/`):** 20 modular experiment scripts (`core.py`, `run_study.py`, `second_order.py`, `q2_seeds.py` through `q15_homotopy_mc_and_baselines.py`, `make_figures.py`, `reproduce_all.py`) outputting deterministic JSON archives and 11 publication figures (`fig1`–`fig11`).
2. **Real LIGO/Virgo & Q16 Pipeline (`scripts/`):**
   - `fetch_ligo_gwosc.py`: Downloads 32 s 4096 Hz HDF5 open data from GWOSC (including Virgo `V1` for `GW170814`), applies Welch PSD whitening + Butterworth bandpass + MAD scaling, and stores published LVK 90% remnant uncertainties (`mf_err`, `chif_err`).
   - `export_gw_frontend.py`: Pure float64 NumPy/SciPy analytic trainer (verified against finite differences to $10^{-10}$), exports 8 compact Float32 browser bundles (`373.1 KB` each, distinct INSP weights), two compressed sample archives, real Dual-SVD gallery cards (`gw1.jpg`–`gw8.jpg`), and `experiments/results/q16_gw_ligo.json`.
   - `sync_frontend_benchmarks.py`: Programmatically mirrors verified JSON results into `frontend/data/benchmarks.json` with a `--check` CI guard preventing any hardcoded/stale UI metrics.
3. **Zero-Build Browser Observatory (`frontend/`):**
   - **Cosmic Space Observatory UI (`index.html`):** Deep obsidian-violet (`#06040b`) + nebula purple (`#a855f7`/`#c084fc`) + crisp starlight-white palette; interactive pointer-steered WebGL binary black hole hero (`#sky`); interactive WebGL quadrupole merger playground (`#play`) wired directly to the live `dual_svd_qnm` & `euclidean_qnm` Web Workers; 3-tab verified research benchmark tables; `file://` protocol guard banner.
   - **Signal Pipeline (`pipeline.js`):** Client-side `.zip` / `.tar.gz` / `.tar` / `.gz` unpacker (`DecompressionStream`), `.csv`/`.tsv`/`.txt`/`.npy`/`.json` decoders, zero-dependency Radix-2 Cooley–Tukey FFT spectral whitening + 35–350 Hz bandpass for raw `~10⁻²¹` strain uploads, peak-envelope alignment (`alignPeak`), and multi-worker pool (`Runner`).
   - **Inference Kernel (`engine.js`):** Runs real Float32 Fourier-MLP forward passes with grid-keyed `u0` and Fourier-feature caches, exact full-space Dual-SVD sampling (`V_r` + `null(J_res)`), Homotopy-MC subspace retraction, trig-recurrence QNM `(M_f, χ_f)` posterior propagation, and oracle-free PDE PPC.
   - **Interactive Evaluation UI (`evaluate.js`):** Logarithmic posterior scale slider ($\alpha \in [10^{-3}, 10]$) with `pendingAlpha` queue safety, toggleable 5-draw posterior spaghetti trajectories, LVK catalog `(M_f, χ_f)` crosshair overlays, and CSV/JSON/SVG clipboard & file downloads.

---

## 9. Feasibility, Computational Cost & Project Planning

### 9.1 Feasibility Analysis
- **Technical Feasibility:** Proven via formal proofs (Lemma 1, Theorems 1–2) and exact finite-difference/HMC verification. Pure NumPy/SciPy analytic differentiation removes GPU/PyTorch barriers for GW export, while zero-build ES6 + Web Workers runs natively in modern browsers with zero backend infrastructure.
- **Computational Feasibility:**
  - *508,814-Parameter 3D Navier–Stokes:* Naive $P \times P$ Hessian storage would require $>2\text{ TB}$ RAM and $\mathcal{O}(10^{17})$ FLOPs. Our $M \times M$ Dual-SVD ($M = 1{,}200$) computes the exact GGN Jacobian & factorization in **72.3 s on CPU** (Nyström $k=250$ in **24.08 s**).
  - *Client-Side Browser Inference:* Each GW BPINN bundle (`P = 2,145`, `rank = 32`, `rank_u = 64`) is **373.1 KB** (100% cached locally) and evaluates 18–24 strain windows across 4 posterior methods in **< 1.5 s** across browser Web Workers.
- **Operational & Privacy Feasibility:** Zero server hosting costs (deployable on GitHub Pages / any static host) and **0 bytes uploaded** when researchers inspect private/custom LIGO strain files.

### 9.2 Project Execution Roadmap (Completed)
- **Stage 1 (Foundations & Core Diagnostics — `E001–E010`):** Proved LLA–NTK equivalence (`Part A`), measured validity radius (`Part B–C`), oracle-free PPC (`Part E`), second-order push-forward (`Q1`), field-complexity scaling (`Q7`), and function-space prior blindness (`Q8`).
- **Stage 2 (Robustness & Scaling Law — `E011–E017`):** Multi-seed/optimizer stability (`Q2`), NTK scaling (`Q3`), Fourier features (`Q4`), 145-run controlled scaling design (`Q6`), valid INSP repair in 1D/2D (`Q9`, `Q9-2D`), and 2D Poisson (`Q11`).
- **Stage 3 (NeurIPS-Grade Upgrades — `E018–E020`):** Nonlinear Burgers (`Q12`), Fourier INSP (`Q9-Fourier`), Multi-chain HMC reference (`Q13`), 508k 3D Navier–Stokes (`Q14` v1 & v2), Homotopy-MC + Inverse Burgers + Deep Ensemble/MFVI baselines (`Q15`), and formal proofs (`THEORY.md`).
- **Stage 4 (Applied GW Pipeline & Frontend Hardening — `Phases A–F`, `E021`):** Real LIGO/Virgo GWOSC ingestion (with Virgo `V1`), band-matched 40–280 Hz Base & INSP GW BPINNs (`Q16`), verified benchmark sync (`benchmarks.json`), faithful browser engine & Radix-2 FFT whitening, wired real WebGL merger playground, cosmic purple UI refresh, automated test suite (`test_frontend.mjs`), and full 311-check audit integration.

---

## 10. Testing, Verification & Validation Strategy (With Numerical Proof)

Every scientific claim and software module is guarded by automated, deterministic verification:

| Verification Layer | Tool / Command | Scope & Pass Criteria | Verified Numerical Result |
|---|---|---|---|
| **1. Analytic Autograd Self-Test** | `scripts/export_gw_frontend.py` | Central finite-difference check of $J_u$ and Kerr ODE Jacobian $J_{\mathrm{phys}}$ | $J_u$ rel. err = **$2.22 \times 10^{-10}$**; $J_{\mathrm{phys}}$ rel. err = **$4.44 \times 10^{-10}$** (threshold $< 10^{-7}$) |
| **2. LLA–NTK & Dual-SVD Exactness** | `run_study.py`, `q14_3d_navier_stokes_500k_v2.json` | Relative Frobenius error vs. direct $P \times P$ inverse | Part A: **$1.131 \times 10^{-11}$**; Q14 Dual-SVD self-test: **$6.543 \times 10^{-12}$** |
| **3. Multi-Chain HMC Convergence** | `q13_hmc_reference.json`, `q15_homotopy_baselines.json` | 3 independent NUTS chains across all 5 PDE regimes | **0 divergences** across all chains; max $\hat{R}_f =$ **$1.025$** ($< 1.03$); min $\text{ESS} =$ **$202$–$450$** |
| **4. Master Scientific & Frontend Audit** | `python experiments/verify_worklog.py` | 299 core PDE/HMC assertions (`E002–E020`) + 12 Q16 GW & frontend integrity checks (`E021`) | **311 / 311 checks passed** (0 failures) |
| **5. Benchmark Parity Guard** | `python scripts/sync_frontend_benchmarks.py --check` | Byte-for-byte equality between `frontend/data/benchmarks.json` and `experiments/results/*.json` | **OK** (0 drift across 5 source JSONs) |
| **6. End-to-End Frontend Integration Suite** | `node scripts/test_frontend.mjs` | Archive unpack (`.zip`, `.tar.gz`), Radix-2 FFT seismic rejection + `alignPeak`, 8 model byte/NaN/INSP checks, 42-waveform inference at $\alpha \in \{0.001, 1.0\}$, HTML ID uniqueness | **7 / 7 checks passed** (LIGO AUC **0.889**, Kerr AUC **0.844**, 0 duplicate HTML IDs) |
| **7. Live HTTP Smoke Test** | `python -m http.server --directory frontend` | HTTP `200 OK` across `/`, `benchmarks.json`, JS modules, models, archives, images | **9 / 9 endpoints `200 OK`** |

---

## 11. Results & In-Depth Quantitative Analysis

### 11.1 Disjoint Fit vs. Validity Regimes & Controlled Prior Scaling (`Part B–E`, `Q2–Q6`, `Q11`)

Across 1D/2D Poisson, 5 seeds × 2 optimizers (Adam & L-BFGS), fixed & NTK parameterizations, and Fourier-feature MLPs, Euclidean weight-space Laplace obeys $\tau(\alpha) = \kappa\sqrt{\alpha}$ with measured log–log slope **0.490–0.515** everywhere:

| Configuration / Experiment | $\kappa$ | Validity Radius $\alpha^* = \kappa^{-2}$ | Null-Space Share ($\|\Delta f_{\mathrm{null}}\|^2$) | 1st-Order Cov. Err | 2nd-Order Cov. Err | Euclidean PPC ($\alpha=1$) |
|---|---:|---:|---:|---:|---:|---:|
| 1D Poisson `tanh` (`σ=0.1, w=16`, Part B) | 17.64 | $3.21 \times 10^{-3}$ | — | — | — | — |
| 1D Poisson `tanh` (`σ=0.2, w=16`, Q1/Part E) | 68.58–74.43 | $1.8\text{–}2.1 \times 10^{-4}$ | **97.1%** | 1.000 | **0.238** | **108.9×** (98% > 10) |
| 1D Poisson 5 Seeds × {Adam, L-BFGS} (`Q2`) | 54.22–76.40 | $< 3.4 \times 10^{-4}$ | >95% | 1.000 | **≤ 0.163** | 57.9–119.1× |
| 1D Poisson NTK Scaling (`w=32, 64`, `Q3`) | 38.16–41.50 | $5.8\text{–}6.9 \times 10^{-4}$ | >95% | >0.99 | — | 32.4× (`w=64`) |
| 1D Poisson Fourier Features (`Q4`) | 69–92 | $1.2\text{–}2.1 \times 10^{-4}$ | **95–98%** | 1.000 | **0.22–0.34** | >100× |
| 2D Poisson `tanh` (`Q11`) | 343–384 | $6.8\text{–}8.5 \times 10^{-6}$ | **81–88%** | 1.000 | **0.04–0.10** | >300× |
| 1D Nonlinear Viscous Burgers (`Q12`) | 55.3 | $3.27 \times 10^{-4}$ | **98.6%** | 1.000 | **0.090** | **181.2×** |
| 3D Navier–Stokes 508k params (`Q14` v2) | 1,019.5 | $9.62 \times 10^{-7}$ | **96.8%** | 1.000 | 0.458 | **117,700×** |

- **Disjoint Regimes:** On 1D Poisson (`Part B`), $\tau < 1$ occurs only at $\sigma_p = 0.01$ where fit error is $0.24$ (**2.7×** the signal RMS); once the network fits ($\sigma_p \ge 0.1$, error $\sim 10^{-3}$), $\kappa = 17.6\text{–}31.0$.
- **Q6 Controlled Scaling Law (145 runs):** Controlling for confounds gives $\kappa \propto \sigma_{\mathrm{prior}}^{1.864 \pm 0.026}$ (95% CI $[1.810, 1.917]$, $R^2 = 0.996$, exact $2$ rejected at $p = 2.5 \times 10^{-5}$), directly confirming **Theorem 2(3)**. Parameter count acts weakly ($\beta_{n_p} = 0.414 \pm 0.015$), while collocation density ($\beta = 0.009 \pm 0.023$) and fit quality ($\beta = -0.001 \pm 0.055$) add nothing once $\sigma_{\mathrm{prior}}$ is controlled. Directly, $\alpha^* \propto \sigma_{\mathrm{prior}}^{-4.05 \pm 0.04}$: doubling $\sigma_{\mathrm{prior}}$ shrinks the valid region by **~16×**.
- **Effective Dimension (`Q7`, `Q7-Fixed`, `Q11`):** At controlled fit quality, rank grows monotonically with spatial frequency ($k = 1 \to 16$: rank $16 \to 48$, participation ratio $4.26 \to 12.43$; 2D $k=1 \to 2$: rank $69 \to 99$) while remaining width-invariant at fixed $k$ (`rank = 22` at $w=16, 32$ for $k=4$; `rank = 55–57` at $w=32, 64$ for $k=8$).

### 11.2 Null-Space Blindness & Valid INSP Partial Repair (`Q8`, `Q9`, `Q9-Fourier`, `Q12`)

- **Theorem 1 Confirmed:** Measured prior precision energy in $\ker(J_{\mathrm{res}})$ is **$1.7 \times 10^{-22}$** ($u$), **$1.7 \times 10^{-19}$** ($u'$), and **$1.6 \times 10^{-16}$** ($u''$) on 1D Poisson (and $< 10^{-15}$ on nonlinear Burgers `Q12`). Adding an $H^1$ prior up to $\lambda = 1{,}000$ leaves $\operatorname{tr}(\Sigma)$ unchanged to 4 digits (`12.574 → 12.565`) and PPC broken (`108.9 → 334.7`).
- **INSP Partial Repair:** Building the data-independent prior from $\ker(J_{\mathrm{phys}}(\theta_0))$ achieves **0.975** (1D), **0.897** (2D), and **0.871–0.875** (GW) overlap with the MAP null space:
  - *1D Poisson (`Q9`, $\lambda=3$):* Matches the oracle null prior—PPC drops **108.9 → 13.2** (vs. oracle `13.6`), $\kappa$ drops to **20.1** (vs. oracle `20.9`), $\alpha^*$ rises to **$2.50 \times 10^{-3}$**, exact width drops **1.28 → 0.389**, at a **1.44×** fit cost.
  - *Nonlinear Burgers (`Q12`) & Fourier (`Q9-Fourier`):* INSP cuts $\kappa$ from **55.3 → 23.1** (Burgers) and **82.4 → 33.7** (Fourier), while $H^1$ leaves $\kappa$ untouched (`55.4` and `81.5`).

### 11.3 Gold-Standard Multi-Chain HMC Reference & Baselines (`Q13`, `Q15`)

Converged multi-chain HMC (0 divergences, $\hat{R} \le 1.026$) decisively separates posterior methods across nonlinear, inverse, and under-determined PDE regimes (`experiments/results/q15_homotopy_baselines.json`):

#### Table A — Nonlinear 1D Viscous Burgers & Inverse Viscosity Discovery ($\nu_{\mathrm{true}} = 0.05$)

| Method | Burgers Std / HMC | Burgers 95% Cov. | Burgers PDE PPC $\downarrow$ | Burgers Cov. Err $\downarrow$ | Inv. Burgers $\nu$ Std / HMC | Inv. Burgers $|\hat{\nu} - \nu|$ $\downarrow$ |
|---|---:|---:|---:|---:|---:|---:|
| **Multi-Chain HMC (Ref.)** | **1.000** | **0.793** | **0.205** | **0.000** | **1.000** | **0.00203** |
| **Dual-SVD LLA (Ours)** | **1.091** | **0.878** | **0.201** | **0.339** | **1.052** | **0.00210** |
| **Homotopy-MC (Ours)** | **1.151** | **0.890** | **0.217** | **0.386** | **1.019** | **0.00203** |
| Single-step MC | 8.420 | 1.000 | 5.490 | 71.181 | 1.047 | 0.00202 |
| 5-PINN Deep Ensemble | 0.572 | 0.622 | 0.120 | 0.988 | **0.061** (16× overconf.) | 0.00207 |
| MFVI (Mean-Field VI) | 4.840 | 1.000 | 2.314 | 21.254 | 0.704 | 0.00364 |
| Euclidean Laplace | **62.363** | 1.000 | **185.525** | **3,885.18** | 1.052 | 0.00210 |

#### Table B — Under-Determined PDE (Missing Boundary Condition, No Interior Data)

| Method | Std / HMC | Cov. Error vs. HMC $\downarrow$ | Mean Shift ($\sigma$) $\downarrow$ | PDE PPC $\downarrow$ |
|---|---:|---:|---:|---:|
| **Dual-SVD LLA** | 0.673 (under-covers) | 0.595 | 1.850 | 0.164 |
| **Homotopy-MC (Ours)** | **0.793** | **0.384** | **1.834** | **0.162** |
| 5-PINN Deep Ensemble | 1.943 | 8.356 | 2.670 | 0.097 |
| MFVI | 0.898 | 0.872 | 2.141 | 1.243 |
| Euclidean Laplace | 8.396 | 11.628 | 2.535 | 76.840 |

**Key Insights:**
1. On determined/data-pinned PDEs (Poisson, Ill-posed, Nonlinear Burgers, Inverse Burgers), **Dual-SVD LLA** matches true HMC within **1–9%** in std while **Euclidean Laplace** explodes **47–91×** (GGN) or **2,269×** (indefinite exact Hessian on Poisson, `Q13`).
2. On **Nonlinear Burgers**, **Homotopy-MC** achieves **>180× lower covariance error** than Single-step MC (`0.386` vs. `71.181`) and matches HMC's inverse viscosity uncertainty within **1.9%** (`nu_sd/hmc = 1.019`), whereas 5-PINN Deep Ensembles collapse to **0.061×** HMC uncertainty (`nu_in_95ci = 0%`).
3. On **Under-Determined PDEs**, LLA genuinely under-covers (`0.673×` HMC std), and **Homotopy-MC** delivers the best physics-consistent covariance recovery (`0.384` vs. LLA `0.595`).

### 11.4 508,814-Parameter 3D Incompressible Navier–Stokes Scaling (`Q14` v2, $M = 1{,}200$)

Scaling 3D Navier–Stokes across widths 32, 128, 256, and 410 ($P = 3{,}428 \to 508{,}814$) confirms $\tau(\alpha) = \kappa\sqrt{\alpha}$ (slope **0.498–0.500** at all 4 scales) and exposes major errors in standard scalable Laplace approximations (`experiments/results/q14_3d_navier_stokes_500k_v2.json`):

| Scalable Laplace Variant ($P = 508{,}814, M = 1{,}200$) | LLA Std / Exact | NL / LLA Std | NL PDE PPC $\downarrow$ | Jac / Sketch Time (s) |
|---|---:|---:|---:|---:|
| **Exact Dual-SVD LLA (Ours)** | **1.000** (err $6.54\times 10^{-12}$) | 607.1× | 117,700.4 | 72.30 |
| **Row-Space Subspace** | **1.002** | 101.1× | 3,024.4 | 72.30 |
| Nyström Dual-SVD ($k = 400$) | 1.824 | — | — | 66.97 |
| Nyström Dual-SVD ($k = 250$) | 5.903 | — | — | 24.08 |
| KFAC Laplace | **2.125** | 209.2× | 76,415.5 | — |
| Last-Layer Laplace | **0.487** (under-covers) | 1.00× | 2.57 | — |
| Diagonal GGN Laplace | **38.583** (38.6× over-est.) | 1.06× | 753.6 | — |

### 11.5 Applied Gravitational-Wave LIGO/Virgo & Kerr Ringdown Suite (`Q16`)

Trained on real 4096 Hz `GW150914` H1 strain and the Kerr $(2,2,0)$ QNM ODE (`P = 2,145`, 40–280 Hz band), the GW BPINNs reproduce every theoretical hallmark of `Q1–Q15` on real observational data (`experiments/results/q16_gw_ligo.json` & `scripts/test_frontend.mjs`):

| Suite & Method ($\alpha = 1.0$) | $\kappa$ | $\alpha^*$ | Null Share | 95% Empirical Cov. | PDE PPC $\chi^2/\text{dof}$ $\downarrow$ | 95% Band Width | GW ROC-AUC $\uparrow$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Real LIGO/Virgo (18 windows, H1/L1/V1)** | | | | | | | |
| Dual-SVD LLA | 1.36 | 0.537 | 99.7% | **97.5%** | **1.03×** (on $\mathcal{M}_{\mathrm{phys}}$) | 3.96 $\sigma$ | **0.889** |
| Homotopy-MC | 1.36 | 0.537 | 99.7% | **97.6%** | **1.03×** (on $\mathcal{M}_{\mathrm{phys}}$) | 3.96 $\sigma$ | **0.889** |
| INSP Laplace (distinct weights) | **0.52** | **3.689** (6.9×) | 97.5% | 99.7% | **5.08×** (3.8× vs Euc.) | 6.12 $\sigma$ | 0.877 |
| Euclidean Laplace (control) | 1.36 | 0.537 | 99.7% | 100.0% | **19.32×** (ALARM) | 9.94 $\sigma$ | 0.889 |
| **Kerr $(2,2,0)$ Ringdown + Glitches (24)** | | | | | | | |
| Dual-SVD LLA | 1.54 | 0.421 | 99.5% | **94.3%** | **1.05×** (on $\mathcal{M}_{\mathrm{phys}}$) | 3.98 $\sigma$ | **0.813 / 0.844\*** |
| Homotopy-MC | 1.54 | 0.421 | 99.5% | **94.4%** | **1.05×** (on $\mathcal{M}_{\mathrm{phys}}$) | 3.98 $\sigma$ | **0.813 / 0.844\*** |
| INSP Laplace (distinct weights) | **0.50** | **4.001** (9.5×) | 97.8% | 98.4% | **4.07×** (4.2× vs Euc.) | 5.72 $\sigma$ | 0.742 |
| Euclidean Laplace (control) | 1.54 | 0.421 | 99.5% | 99.7% | **17.25×** (ALARM) | 9.23 $\sigma$ | 0.813 |

*\*Python float64 exact kernel gives `0.813`; browser Float32 Web Worker (`test_frontend.mjs`) gives `0.844`. At $\alpha = 0.001$ ($\tau = 0.043 \ll 1$, inside $\alpha^*$), Euclidean Laplace drops back onto $\mathcal{M}_{\mathrm{phys}}$ with $\text{PPC} = 1.04\times$ (LIGO) and $1.02\times$ (Kerr), visually confirming the validity boundary in real time.*

---

## 12. Innovativeness, Theoretical Depth & Honest Scope Boundaries

### What Is Genuinely Novel
1. **Unifying Sloppy-Model Geometry with B-PINN Posteriors:** Proving *why* conventional $L^2$/$H^1$ function-space priors fail (**Theorem 1**) and *why* the prior-scaling exponent is strictly sub-quadratic $\gamma_\sigma < 2$ (**Theorem 2**) moves the field beyond empirical heuristics to first-principles geometry.
2. **HMC-Adjudicated Regime Separation:** Resolving the apparent paradox between LLA and nonlinear Laplace by proving via converged multi-chain HMC that LLA is accurate on determined/data-pinned PDEs (where $\ker(J_{\mathrm{res}})$ is function-preserving) and fails specifically on under-determined PDEs, where **Homotopy-MC** retraction excels.
3. **508k-Parameter Exact Dual-SVD Scaling:** Demonstrating exact GGN Laplace on a 3D Navier–Stokes network over half a million parameters on CPU—and exposing 38.6× Diagonal GGN inflation and 2.13× KFAC error.
4. **Zero-Build Real-Data Browser Observatory:** Bridging NeurIPS-level differential-geometric UQ directly to real 4096 Hz LIGO/Virgo GWOSC strain with client-side FFT whitening, full-space Dual-SVD Web Workers, and CI-verified benchmark parity (`311/311` checks).

### Honest Scope Boundaries (Critical for Peer Review)
- **Can claim:** Exact LLA–NTK equivalence (Lemma 1); continuum null-space blindness of first-order Gaussian function-space priors (Theorem 1); universal $\tau(\alpha) = \kappa\sqrt{\alpha}$ with sloppy sub-quadratic scaling $\gamma_\sigma = 1.864 \pm 0.026$ (Theorem 2 & Q6); HMC-verified accuracy of Dual-SVD LLA (determined PDEs) and Homotopy-MC (nonlinear, inverse, and under-determined PDEs); exact Dual-SVD scaling to $508{,}814$ 3D Navier–Stokes parameters; and an applied GW diagnostic showcase on 4 real GWOSC catalog mergers + Kerr ringdowns.
- **Cannot claim:** That INSP is a free fix (it carries a real 1.4–1.6× fit-error tradeoff and only partially shrinks null-space variance); that $\alpha^* = \kappa^{-2}$ holds tightly per individual run without scatter (mean ratio 0.992, factor-2–3 per-run band); that effective dimension is architecture-independent; or that the applied Q16 GW showcase replaces full LVK IMRPhenom/SEOBNR Bayesian parameter estimation (`Bilby`/`LALInference`).

---

## 13. Conclusion & Future Scope

### Conclusion
This project diagnoses, localizes, proves, and repairs the curved-manifold posterior failure in Bayesian Physics-Informed Neural Networks. Rather than treating the Laplace/NTK-GP equivalence as an end in itself, we demonstrate that the physics residual Jacobian $J_{\mathrm{res}}$ has an exponentially sloppy spectrum whose high-codimension null space $\ker(J_{\mathrm{res}})$ governs **81%–99.7%** of nonlinear weight-space variance. Standard Euclidean weight-space Laplace steps tangentially off $\mathcal{M}_{\mathrm{phys}}$, while first-order function-space priors are provably blind to $\ker(J_{\mathrm{res}})$. By combining **Exact $M \times M$ Dual-SVD LLA** (scalable to $508{,}814$ 3D Navier–Stokes parameters), **Homotopy-MC manifold retraction** (matching multi-chain HMC across nonlinear, inverse, and under-determined PDEs), **Initialisation Null-Space Priors (INSP)**, and **oracle-free PDE residual PPCs**—and validating the complete stack end-to-end on both 311 automated checks and real 4096 Hz LIGO/Virgo gravitational-wave data in an interactive zero-build browser observatory—we establish a rigorous, practical foundation for trustworthy scientific UQ.

### Future Scope
1. **Full Relativistic Waveform & Multi-Detector Coherent B-PINNs:** Extend `Q16` from single-detector Kerr $(2,2,0)$ ringdown ODEs to coupled multi-detector (H1+L1+V1) coherent phase-time-delay models incorporating inspiral–merger–ringdown (IMRPhenom/EOB) physics and overtone modes $(2,2,1)$ for precision No-Hair Theorem tests.
2. **Adaptive Nyström–Homotopy Hybrid Solvers:** Combine randomized Nyström Dual-SVD sketches with adaptive step-size Homotopy-MC on GPUs/WebGPU to bring manifold-retracted nonlinear UQ to million-parameter 3D transient multiphysics PDEs.
3. **Second-Order & Riemannian Priors Beyond INSP:** Investigate curvature-aware / Riemannian metric priors on $\mathcal{M}_{\mathrm{phys}}$ that constrain $\ker(J_{\mathrm{res}})$ without the 1.4–1.6× MAP fit penalty of isotropic/initialization null-space shrinkage.
4. **Extension to Neural Operators (FNO / DeepONet):** Apply the $\tau(\alpha) = \kappa\sqrt{\alpha}$ validity-radius diagnostic and Theorem 1 null-space analysis to Bayesian Fourier Neural Operators and DeepONets.
5. **Streaming Observatory Integration:** Connect the client-side FFT + Web Worker engine to live GraceDB / GWOSC public alert streams for real-time low-latency glitch vetting and educational outreach.

---

## 14. References

1. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707.
2. Yang, L., Meng, X., & Karniadakis, G. E. (2021). B-PINNs: Bayesian physics-informed neural networks for forward and inverse PDE problems with noisy data. *Journal of Computational Physics*, 425, 109913.
3. Psaros, A. F., Meng, X., Zou, Z., Guo, L., & Karniadakis, G. E. (2023). Uncertainty quantification in scientific machine learning: Methods, metrics, and comparisons. *Journal of Computational Physics*, 477, 111902.
4. Jacot, A., Gabriel, F., & Hongler, C. (2018). Neural tangent kernel: Convergence and generalization in neural networks. *Advances in Neural Information Processing Systems (NeurIPS)*, 31.
5. Wang, S., Yu, X., & Perdikaris, P. (2022). When and why PINNs fail to train: A neural tangent kernel perspective. *Journal of Computational Physics*, 449, 110768.
6. Wang, S., Teng, Y., & Perdikaris, P. (2021). Understanding and mitigating gradient flow pathologies in physics-informed neural networks. *SIAM Journal on Scientific Computing*, 43(5), A3055–A3081.
7. Tancik, M., Srinivasan, P., Mildenhall, B., Fridovich-Keil, S., Raghavan, N., Singhal, U., Ramamoorthi, R., Barron, J., & Ng, R. (2020). Fourier features let networks learn high frequency functions in low dimensional domains. *NeurIPS*, 33, 7537–7547.
8. MacKay, D. J. C. (1992). A practical Bayesian framework for backpropagation networks. *Neural Computation*, 4(3), 448–472.
9. Khan, M. E., Immer, A., Abedi, E., & Korzepa, M. (2019). Approximate inference turns deep networks into Gaussian processes. *NeurIPS*, 32.
10. Immer, A., Korzepa, M., & Bauer, M. (2021). Improving predictions of Bayesian neural nets via local linearization. *AISTATS*, PMLR 130, 703–711.
11. Daxberger, E., Kristiadi, A., Immer, A., Eschenhagen, R., Bauer, M., & Hennig, P. (2021). Laplace Redux — Effortless Bayesian Deep Learning. *NeurIPS*, 34, 20089–20103.
12. Ritter, H., Botev, A., & Barber, D. (2018). A scalable Laplace approximation for neural networks. *ICLR*.
13. Neal, R. M. (2011). MCMC using Hamiltonian dynamics. In *Handbook of Markov Chain Monte Carlo* (pp. 113–162). Chapman & Hall/CRC.
14. Hoffman, M. D., & Gelman, A. (2014). The No-U-Turn Sampler: Adaptively setting path lengths in Hamiltonian Monte Carlo. *Journal of Machine Learning Research*, 15(47), 1593–1623.
15. Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS*, 30.
16. Blundell, C., Cornebise, J., Kavukcuoglu, K., & Wierstra, D. (2015). Weight uncertainty in neural network. *ICML*, PMLR 37, 1613–1622.
17. Transtrum, M. K., Machta, B. B., & Sethna, J. P. (2010). Why are nonlinear fits to data so challenging? *Physical Review Letters*, 104(6), 060201.
18. Transtrum, M. K., Machta, B. B., Brown, K. S., Daniels, B. C., Myers, C. R., & Sethna, J. P. (2015). Perspective: Sloppiness and emergent theories in physics, biology, and beyond. *Journal of Chemical Physics*, 143(1), 010901.
19. Halko, N., Martinsson, P. G., & Tropp, J. A. (2011). Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions. *SIAM Review*, 53(2), 217–288.
20. Berti, E., Cardoso, V., & Will, C. M. (2006). On gravitational-wave spectroscopy of massive black holes with the space interferometer LISA. *Physical Review D*, 73(6), 064030.
21. Abbott, B. P., et al. (LIGO Scientific Collaboration & Virgo Collaboration) (2016). Observation of gravitational waves from a binary black hole merger. *Physical Review Letters*, 116(6), 061102.
22. Abbott, B. P., et al. (2017). GW170814: A three-detector observation of gravitational waves from a binary black hole coalescence. *Physical Review Letters*, 119(14), 141101.
23. Abbott, B. P., et al. (2019). GWTC-1: A gravitational-wave transient catalog of compact binary mergers observed by LIGO and Virgo during the first and second observing runs. *Physical Review X*, 9(3), 031040.
24. Abbott, R., et al. (2020). GW190521: A binary black hole merger with a total mass of $150\,M_\odot$. *Physical Review Letters*, 125(10), 101102.
25. Abbott, R., et al. (2021). Open data from the first and second observing runs of Advanced LIGO and Advanced Virgo (GWOSC). *SoftwareX*, 13, 100658.
