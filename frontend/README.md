# Gravitational Waves — BPINN-NTK Browser Observatory (`frontend/`)

Zero-build static web observatory demonstrating **Bayesian Physics-Informed Neural Network (BPINN-NTK)** curved-manifold uncertainty quantification on real LIGO/Virgo GWOSC open strain data and Kerr `(2,2,0)` ringdown waveforms — running entirely in client-side Web Workers with zero bytes uploaded.

---

## Quick Start

Because browsers block `fetch()` and Web Workers over `file://`, serve `frontend/` over local HTTP from the repository root:

```bash
python -m http.server 8080 --directory frontend
```

Then open **http://localhost:8080** in your browser.

---

## Architecture

| File / Directory | Purpose |
|---|---|
| `index.html` | Monochrome observatory UI, pointer-reactive WebGL binary black-hole hero, interactive merger + Kerr QNM playground (wired to the real BPINN Web Worker), live posterior diagnosis drawer, verified research benchmarks, and real LIGO gallery. |
| `pipeline.js` | Browser-side archive unpacker (`.zip`, `.tar.gz`, `.tar`, `.gz`), decoders (`.csv`, `.tsv`, `.txt`, `.npy`, `.json`), zero-dependency Radix-2 FFT spectral whitening + 35–350 Hz bandpass, peak-envelope alignment (`alignPeak`), model loader, Web Worker pool, and summary metrics (`window.GWBPINN`). |
| `engine.js` | Web Worker inference kernel running exported Float32 Fourier-MLP BPINNs (`P = 2,145`, 40–280 Hz LIGO band) across four posterior geometries: **Dual-SVD LLA**, **Homotopy-MC** manifold retraction, **Initialisation Null-Space Prior (INSP) Laplace**, and full-space **Euclidean Laplace** (`V_r` + `null(J_res)`), plus posterior-propagated Kerr `(2,2,0)` `(M_f, χ_f)` QNM inference and oracle-free PDE residual PPC. |
| `evaluate.js` | Interactive evaluation controller: drag-and-drop staging, logarithmic posterior scale `α ∈ [10⁻³, 10]` sweep with `pendingAlpha` queue safety, live SVG charts (whitened strain + 95% band + 5 posterior draws, log-scaled PPC comparison, inferred vs. catalog `(M_f, χ_f)` ellipses), and CSV / JSON / SVG export & download. |
| `data/benchmarks.json` | Verified research benchmarks generated directly from `experiments/results/*.json` via `scripts/sync_frontend_benchmarks.py` (never hardcoded). |
| `models/*.json`, `*.b64.txt` | 8 compact float32 browser bundles (4 methods × 2 physics families: `imr` and `qnm`) containing weights, stacked `J_res` Dual-SVD factors (`V_r`, `Phi_r`, `S_r`, `post_std`), and orthonormal `J_u` projection bases (`U_u`, `S_u`). `insp_*` uses genuinely distinct INSP-regularized weights. |
| `samples/*.b64.txt` | Two one-click bundled datasets: `ligo_gwosc_events.zip.b64.txt` (18 real H1/L1/V1 GWOSC strain + off-source control windows for GW150914, GW170104, GW170814, GW190521) and `kerr_ringdown_suite.tar.gz.b64.txt` (16 Kerr ringdowns + 8 blip glitches). |
| `img/` | 8 real Dual-SVD BPINN observatory cards (`gw1.jpg`–`gw8.jpg`) and 6 verified research figures copied from `experiments/results/`. |

---

## Rebuilding Data, Models & Benchmarks

Run from the repository root (requires `numpy`, `scipy`, `matplotlib`, `h5py`, `requests`):

```bash
# 1. Fetch & Welch-whiten real 4096 Hz LIGO/Virgo GWOSC open strain (H1, L1, V1)
python scripts/fetch_ligo_gwosc.py

# 2. Train Base & INSP Fourier-MLP BPINNs, compute stacked J_res Dual-SVD,
#    emit experiments/results/q16_gw_ligo.json, and export all browser assets
python scripts/export_gw_frontend.py

# 3. Sync frontend/data/benchmarks.json from experiments/results/*.json
python scripts/sync_frontend_benchmarks.py
```

---

## Uploading Custom Strain Data

Drop individual files, a folder, or `.zip` / `.tar.gz` archives into the evaluator:
- **Formats:** `.csv` / `.tsv` / `.txt` (1-column strain or 2-column `t, strain`), `.npy` (`[N]` or `[N, 2]`, float32/float64), `.json` (`strain_whitened`, `strain`, `h`, or `y`, plus optional `t_rel`).
- **Raw vs. whitened strain:** Leave whitening on **Automatic** — raw unwhitened strain (`|strain| < 10⁻¹⁰`, e.g. `~10⁻²¹` GWOSC ASCII exports) is automatically FFT-whitened and 35–350 Hz bandpassed in the browser. Enable **Auto-center window on peak strain envelope** for unaligned windows.
- **Optional labels:** Include a `labels.csv` (`filename,label,mf_solar,chif,snr`) or organize files under `gw/` / `ringdown/` vs. `background/` / `glitch/` folders to unlock GW detection ROC-AUC and catalog `(M_f, χ_f)` reference crosshairs.

---

## Automated Testing & Verification

```bash
# Run zero-dependency Node.js integration tests (archives, FFT whitening, 8 models, LIGO & Kerr inference, HTML integrity)
node scripts/test_frontend.mjs

# Verify benchmark parity with experiments/results/*.json
python scripts/sync_frontend_benchmarks.py --check

# Run full repository audit (299 core PDE/HMC checks + Q16 GW & frontend integrity checks)
python experiments/verify_worklog.py
```
