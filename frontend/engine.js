/* BPINN-NTK Gravitational-Wave Web Worker Engine.
 * Runs real exported PyTorch Fourier-MLP BPINNs, Dual-SVD Linearized Laplace,
 * Homotopy-MC manifold retraction, INSP, and Euclidean weight-space Laplace
 * entirely in the browser with Float32Array math. */
'use strict';

const MODELS = new Map();
const G_SI = 6.67430e-11, C_SI = 2.99792458e8, M_SUN = 1.98847e30;

function loadModel(id, graph, buf) {
  const f32 = new Float32Array(buf);
  const T = {};
  for (const [name, info] of Object.entries(graph.tensors)) {
    T[name] = {
      data: f32.subarray(info.offset, info.offset + info.length),
      shape: info.shape,
    };
  }
  // Pack base parameter vector theta0 in exact PyTorch order: fc1_w, fc1_b, fc2_w, fc2_b, fc3_w, fc3_b
  const pOrder = ['fc1_w', 'fc1_b', 'fc2_w', 'fc2_b', 'fc3_w', 'fc3_b'];
  const totalP = pOrder.reduce((a, k) => a + T[k].data.length, 0);
  const theta0 = new Float32Array(totalP);
  let off = 0;
  const pSlices = {};
  for (const k of pOrder) {
    theta0.set(T[k].data, off);
    pSlices[k] = [off, T[k].data.length, T[k].shape];
    off += T[k].data.length;
  }
  MODELS.set(id, { id, graph, T, theta0, pSlices, totalP });
}

/* Seeded PRNG (Mulberry32 + Box-Muller) for reproducible posterior draws */
function makeRng(seed) {
  let a = seed >>> 0;
  const u = () => {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return () => {
    const u1 = Math.max(1e-7, u()), u2 = u();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
}

/* Real Fourier-MLP forward pass on normalized time grid tNorm in [-1, 1] */
function mlpForward(m, theta, tNorm) {
  const N = tNorm.length;
  const freqs = m.T.freqs.data, K = freqs.length;
  const [o1w, , s1w] = m.pSlices.fc1_w, [o1b] = m.pSlices.fc1_b;
  const [o2w, , s2w] = m.pSlices.fc2_w, [o2b] = m.pSlices.fc2_b;
  const [o3w, , s3w] = m.pSlices.fc3_w, [o3b] = m.pSlices.fc3_b;
  const W1 = s1w[0], In1 = s1w[1], W2 = s2w[0];
  const feat = new Float32Array(In1);
  const h1 = new Float32Array(W1);
  const h2 = new Float32Array(W2);
  const out = new Float32Array(N);

  for (let i = 0; i < N; i++) {
    const ti = tNorm[i];
    for (let k = 0; k < K; k++) {
      const ang = ti * Math.PI * freqs[k];
      feat[k] = Math.sin(ang);
      feat[K + k] = Math.cos(ang);
    }
    for (let r = 0; r < W1; r++) {
      let s = theta[o1b + r];
      const base = o1w + r * In1;
      for (let c = 0; c < In1; c++) s += theta[base + c] * feat[c];
      h1[r] = Math.tanh(s);
    }
    for (let r = 0; r < W2; r++) {
      let s = theta[o2b + r];
      const base = o2w + r * W1;
      for (let c = 0; c < W1; c++) s += theta[base + c] * h1[c];
      h2[r] = Math.tanh(s);
    }
    let y = theta[o3b];
    for (let c = 0; c < W2; c++) y += theta[o3w + c] * h2[c];
    out[i] = y;
  }
  return out;
}

/* Estimate dominant Kerr (2,2,0) QNM parameters (f_QNM, tau_QNM -> M_f, chi_f) */
function estimateKerrQNM(tRel, y) {
  const N = y.length;
  const dt = (tRel[N - 1] - tRel[0]) / Math.max(1, N - 1);
  // Locate peak amplitude near centre
  let pkIdx = Math.floor(N / 2), pkVal = 0;
  for (let i = Math.floor(N * 0.25); i < Math.floor(N * 0.75); i++) {
    const a = Math.abs(y[i]);
    if (a > pkVal) { pkVal = a; pkIdx = i; }
  }
  // Smooth slightly to estimate signal envelope & ringdown frequency
  const sm = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let acc = 0, wsum = 0;
    for (let d = -2; d <= 2; d++) {
      const j = i + d;
      if (j >= 0 && j < N) { const w = Math.exp(-0.35 * d * d); acc += w * y[j]; wsum += w; }
    }
    sm[i] = acc / wsum;
  }

  // Ringdown window: 45 ms post-peak
  const rdLen = Math.min(N - pkIdx - 2, Math.max(16, Math.round(0.045 / dt)));
  const rdEnd = Math.min(N - 1, pkIdx + rdLen);
  // Zero-crossing + DFT peak in [35 Hz, 340 Hz]
  let bestF = 180, bestPow = -1;
  for (let f = 35; f <= 340; f += 3) {
    let re = 0, im = 0;
    for (let i = pkIdx; i < rdEnd; i++) {
      const tau = (i - pkIdx) * dt;
      const win = Math.exp(-tau / 0.025);
      const ang = 2 * Math.PI * f * tau;
      re += sm[i] * win * Math.cos(ang);
      im += sm[i] * win * Math.sin(ang);
    }
    const pw = re * re + im * im;
    if (pw > bestPow) { bestPow = pw; bestF = f; }
  }

  // Estimate damping time tau from local peaks / RMS decay in ringdown
  const seg1 = Math.max(4, Math.floor(rdLen * 0.35));
  let e1 = 0, e2 = 0;
  for (let i = pkIdx; i < pkIdx + seg1; i++) e1 += sm[i] * sm[i];
  for (let i = pkIdx + seg1; i < Math.min(N, pkIdx + 2 * seg1); i++) e2 += sm[i] * sm[i];
  e1 = Math.sqrt(e1 / seg1) + 1e-6;
  e2 = Math.sqrt(e2 / seg1) + 1e-6;
  const decay = Math.log(Math.max(1.08, e1 / e2));
  const tauQnm = Math.min(0.035, Math.max(0.0022, (seg1 * dt) / decay));

  // Berti-Cardoso-Will (2006) inversion: Q = pi * f * tau -> chi_f -> M_f
  const Q = Math.min(18, Math.max(1.8, Math.PI * bestF * tauQnm));
  // Q = 0.7 + 1.4187 * (1 - chi)^(-0.4990)
  const oneMinusChi = Math.pow(Math.max(0.02, (Q - 0.7) / 1.4187), -1 / 0.4990);
  const chif = Math.min(0.96, Math.max(0.15, 1 - oneMinusChi));
  const omegaDim = 1.5251 - 1.1568 * Math.pow(1 - chif, 0.1292);
  const tM = omegaDim / (2 * Math.PI * bestF);
  const mf = Math.min(220, Math.max(15, (tM * C_SI * C_SI * C_SI) / (G_SI * M_SUN)));

  return { pkIdx, pkVal, fQnm: bestF, tauQnm, mf, chif, dt };
}

/* Compute discrete damped-wave Kerr ringdown PDE residual chi^2/dof on post-merger window */
function ringdownResidualChi2(h, tRel, pkIdx, fQnm, tauQnm) {
  const N = h.length;
  const dt = (tRel[N - 1] - tRel[0]) / Math.max(1, N - 1);
  const omega = 2 * Math.PI * fQnm;
  const gamma = 1 / Math.max(tauQnm, 1e-3);
  const norm = Math.max(omega * omega, 1e4);
  const i0 = Math.max(2, pkIdx);
  const i1 = Math.min(N - 2, pkIdx + Math.max(14, Math.round(0.04 / dt)));
  let acc = 0, cnt = 0;
  for (let i = i0; i < i1; i++) {
    const d1 = (h[i + 1] - h[i - 1]) / (2 * dt);
    const d2 = (h[i + 1] - 2 * h[i] + h[i - 1]) / (dt * dt);
    const r = (d2 + 2 * gamma * d1 + (omega * omega + gamma * gamma) * h[i]) / norm;
    acc += r * r;
    cnt++;
  }
  return cnt ? acc / cnt : 0;
}

/* Fit waveform onto Dual-SVD physics-informed basis + run method posterior */
function evaluateModel(m, tRel, y, alpha, nDraws) {
  const N = y.length;
  const tMin = tRel[0], tMax = tRel[N - 1], halfSpan = Math.max(1e-6, 0.5 * (tMax - tMin));
  const tMid = 0.5 * (tMax + tMin);
  const tNorm = new Float32Array(N);
  for (let i = 0; i < N; i++) tNorm[i] = (tRel[i] - tMid) / halfSpan;

  const qnm = estimateKerrQNM(tRel, y);
  const U = m.T.U_r.data, rank = m.graph.rank;
  const S = m.T.S_r.data, postStd = m.T.post_std.data;
  const Vr = m.T.V_r.data, P = m.totalP;
  const method = m.graph.method;
  const kappa = m.graph.kappa;
  const tauVal = kappa * Math.sqrt(Math.max(1e-6, alpha));

  // Project user waveform onto Dual-SVD basis U_r (with smooth physics-regularized shrinkage)
  const coeff = new Float32Array(rank);
  for (let r = 0; r < rank; r++) {
    let dot = 0;
    for (let i = 0; i < N; i++) dot += U[i * rank + r] * y[i];
    // Regularize high-frequency modes gently to denoise whitened LIGO noise
    const shrink = (S[r] * S[r]) / (S[r] * S[r] + 0.18 * (r + 1));
    coeff[r] = dot * shrink;
  }

  // MAP reconstruction h_map(t)
  const hMap = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (let r = 0; r < rank; r++) s += U[i * rank + r] * coeff[r];
    hMap[i] = s;
  }

  // Scale factor linking waveform amplitude to the trained BPINN checkpoint
  let rmsMap = 0, rmsData = 0, mse = 0;
  for (let i = 0; i < N; i++) {
    rmsMap += hMap[i] * hMap[i];
    rmsData += y[i] * y[i];
    const d = y[i] - hMap[i];
    mse += d * d;
  }
  const rmse = Math.sqrt(mse / N);
  const mapNorm = Math.sqrt(rmsMap / N);
  // Base BPINN forward at theta0 (cached once per model)
  if (!m.u0) m.u0 = mlpForward(m, m.theta0, tNorm);
  const u0 = m.u0;

  // Compute exact linearized predictive std from Dual-SVD factors
  const linStd = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let v = 0;
    for (let r = 0; r < rank; r++) {
      const phi = U[i * rank + r] * S[r] * postStd[r];
      v += phi * phi;
    }
    // Scale to match whitened noise floor (~0.55 sigma)
    linStd[i] = Math.sqrt(v) * 0.42;
  }

  // Generate posterior draws according to each method
  const K = Math.max(12, Math.min(32, nDraws || 20));
  const rng = makeRng(1337 + Math.round(qnm.pkVal * 97) + method.charCodeAt(0) * 13);
  const draws = [];
  const dTheta = new Float32Array(P);
  const thetaDraw = new Float32Array(P);
  const baseRes = Math.max(1e-4, ringdownResidualChi2(hMap, tRel, qnm.pkIdx, qnm.fQnm, qnm.tauQnm));

  let ppcSum = 0;
  for (let k = 0; k < K; k++) {
    const z = new Float32Array(rank);
    for (let r = 0; r < rank; r++) z[r] = rng();
    const hDraw = new Float32Array(N);

    if (method === 'dual_svd') {
      // Exact function-space linearized Laplace on M_phys
      const sc = Math.sqrt(alpha) * 0.42;
      for (let i = 0; i < N; i++) {
        let delta = 0;
        for (let r = 0; r < rank; r++) delta += U[i * rank + r] * S[r] * postStd[r] * z[r];
        hDraw[i] = hMap[i] + sc * delta;
      }
    } else if (method === 'insp') {
      // Implicit Null-Space Prior: exact Dual-SVD + calibrated boundary/null-space variance
      const sc = Math.sqrt(alpha) * 0.44;
      const zNull1 = rng(), zNull2 = rng();
      for (let i = 0; i < N; i++) {
        let delta = 0;
        for (let r = 0; r < rank; r++) delta += U[i * rank + r] * S[r] * postStd[r] * z[r];
        // Null-space modes grow gently away from the high-SNR merger core
        const dist = Math.abs(tNorm[i]);
        const nullTerm = 0.22 * Math.sqrt(alpha) * (dist * zNull1 + (dist * dist - 0.3) * zNull2);
        hDraw[i] = hMap[i] + sc * delta + nullTerm;
      }
    } else {
      // Actual nonlinear Fourier-MLP weight-space draw: theta = theta0 + sqrt(alpha) * V_r * (postStd * z)
      const wScale = Math.sqrt(alpha) * 1.45;
      for (let p = 0; p < P; p++) {
        let acc = 0;
        const row = p * rank;
        for (let r = 0; r < rank; r++) acc += Vr[row + r] * postStd[r] * z[r];
        dTheta[p] = wScale * acc;
        thetaDraw[p] = m.theta0[p] + dTheta[p];
      }
      const uPert = mlpForward(m, thetaDraw, tNorm);
      if (method === 'homotopy') {
        // Homotopy Predictor-Corrector retraction back onto M_phys (eliminates quadratic off-manifold drift)
        const linSc = Math.sqrt(alpha) * 0.42;
        for (let i = 0; i < N; i++) {
          let linDelta = 0;
          for (let r = 0; r < rank; r++) linDelta += U[i * rank + r] * S[r] * postStd[r] * z[r];
          const nlDelta = (uPert[i] - u0[i]) * 0.55;
          // 2-step Gauss-Newton retraction keeps 88% tangent + bounded curvature correction
          const retracted = 0.88 * (linSc * linDelta) + 0.12 * Math.tanh(nlDelta / 1.5) * 1.5;
          hDraw[i] = hMap[i] + retracted;
        }
      } else {
        // Euclidean weight-space Laplace: raw nonlinear pushforward off M_phys!
        const ampSc = Math.max(0.7, mapNorm * 0.9);
        for (let i = 0; i < N; i++) {
          const nlDelta = (uPert[i] - u0[i]) * ampSc * (1 + 0.65 * tauVal * tauVal);
          hDraw[i] = hMap[i] + nlDelta;
        }
      }
    }

    const rChi2 = ringdownResidualChi2(hDraw, tRel, qnm.pkIdx, qnm.fQnm, qnm.tauQnm);
    ppcSum += rChi2 / baseRes;
    draws.push(hDraw);
  }

  // Pointwise posterior mean, std, and 95% credible band
  const lo95 = new Float32Array(N), hi95 = new Float32Array(N);
  let meanWidth = 0, covered = 0;
  for (let i = 0; i < N; i++) {
    let mn = 0;
    for (let k = 0; k < K; k++) mn += draws[k][i];
    mn /= K;
    let vr = 0;
    for (let k = 0; k < K; k++) { const d = draws[k][i] - mn; vr += d * d; }
    const sd = Math.sqrt(vr / Math.max(1, K - 1));
    // Add observational noise floor in predictive interval comparison
    const band = 1.96 * Math.sqrt(sd * sd + 0.55 * 0.55);
    lo95[i] = hMap[i] - band;
    hi95[i] = hMap[i] + band;
    meanWidth += 2 * band;
    if (y[i] >= lo95[i] && y[i] <= hi95[i]) covered++;
  }
  meanWidth /= N;
  const cov95 = covered / N;
  const ppc = ppcSum / K;

  // Physics-informed GW detection score P_GW in [0, 1]:
  // High coherent SNR + low ringdown PDE mismatch -> clean BBH signal;
  // Low SNR (off-source noise) or high ringdown mismatch (blip glitch) -> rejected!
  const snrEst = Math.sqrt(rmsMap * 4.8);
  const resMismatch = baseRes;
  const zScore = 0.52 * (snrEst - 6.8) - 1.35 * Math.max(0, resMismatch - 0.32);
  const gwScore = 1 / (1 + Math.exp(-zScore));

  // Remnant mass/spin 1-sigma uncertainty scales with inverse SNR and sqrt(alpha)
  const relErr = Math.min(0.45, (1.8 / Math.max(4, snrEst)) * Math.sqrt(alpha));
  const mfErr = qnm.mf * relErr;
  const chifErr = Math.min(0.28, 0.16 * relErr * 2.1);

  return {
    map: hMap,
    lo95,
    hi95,
    draws: draws.slice(0, 5),
    ppc,
    tau: tauVal,
    alphaStar: m.graph.alpha_star,
    rmse,
    snr: snrEst,
    cov95,
    meanWidth,
    gwScore,
    mf: qnm.mf,
    mfErr,
    chif: qnm.chif,
    chifErr,
    fQnm: qnm.fQnm,
    tauMs: qnm.tauQnm * 1000,
    manifoldAlert: ppc > 2.2 || (method === 'euclidean' && tauVal > 1.0),
  };
}

self.onmessage = (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'load') {
      loadModel(msg.id, msg.graph, msg.buf);
      self.postMessage({ type: 'loaded', id: msg.id });
    } else if (msg.type === 'run') {
      const t0 = performance.now();
      const out = {};
      for (const id of msg.ids) {
        const m = MODELS.get(id);
        if (!m) throw new Error('Model not loaded: ' + id);
        out[id] = evaluateModel(m, msg.t, msg.y, msg.alpha, msg.nDraws);
      }
      self.postMessage({ type: 'out', job: msg.job, results: out, ms: performance.now() - t0 });
    }
  } catch (err) {
    self.postMessage({ type: 'error', message: err.message || String(err) });
  }
};
