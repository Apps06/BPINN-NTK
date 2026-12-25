"""Fetch and whiten real LIGO GWOSC open strain data for frontend showcase.

Uses gwosc + gwpy (or direct GWOSC API fallback) to download 32s strain segments
around iconic LIGO BBH mergers (H1 & L1), applies Welch-PSD whitening + bandpass
filtering, and extracts clean 256-sample merger windows + real off-source
background controls into data/ligo_gwosc/.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import numpy as np
from scipy import signal

OUT_DIR = Path("data/ligo_gwosc")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Real catalog BBH events with published LVK remnant properties (GWTC-1 / GWTC-2)
EVENTS = [
    {
        "id": "GW150914",
        "gps": 1126259462.42,
        "detectors": ["H1", "L1"],
        "band": [35.0, 350.0],
        "m1": 35.6,
        "m2": 30.6,
        "mf": 63.1,
        "mf_err": 3.3,
        "chif": 0.69,
        "chif_err": 0.05,
        "snr": 24.4,
        "dist_mpc": 440,
        "desc": "First direct detection of gravitational waves (O1 heavy BBH).",
    },
    {
        "id": "GW170104",
        "gps": 1167559936.60,
        "detectors": ["H1", "L1"],
        "band": [35.0, 350.0],
        "m1": 31.0,
        "m2": 20.1,
        "mf": 49.1,
        "mf_err": 4.1,
        "chif": 0.66,
        "chif_err": 0.08,
        "snr": 13.8,
        "dist_mpc": 960,
        "desc": "O2 binary black hole merger at 960 Mpc.",
    },
    {
        "id": "GW170814",
        "gps": 1186741861.53,
        "detectors": ["H1", "L1", "V1"],
        "band": [35.0, 350.0],
        "m1": 30.7,
        "m2": 25.3,
        "mf": 53.2,
        "mf_err": 2.8,
        "chif": 0.72,
        "chif_err": 0.06,
        "snr": 17.7,
        "dist_mpc": 580,
        "desc": "First three-detector BBH observation (Hanford, Livingston, Virgo).",
    },
    {
        "id": "GW190521",
        "gps": 1242442967.45,
        "detectors": ["H1", "L1"],
        "band": [22.0, 220.0],
        "m1": 85.0,
        "m2": 66.0,
        "mf": 142.0,
        "mf_err": 22.0,
        "chif": 0.72,
        "chif_err": 0.10,
        "snr": 14.3,
        "dist_mpc": 3920,
        "desc": "Intermediate-mass black hole merger with prominent ringdown.",
    },
]


def fetch_gwosc_32s_hdf5(event_id: str, det: str) -> tuple[np.ndarray, float, float]:
    """Download the compact 32s 4096Hz HDF5 strain file directly from the official GWOSC API (~1 MB)."""
    import io
    import h5py
    import requests

    api_urls = [
        f"https://gwosc.org/eventapi/json/GWTC-1-confident/{event_id}",
        f"https://gwosc.org/eventapi/json/GWTC-2-confident/{event_id}",
        f"https://gwosc.org/eventapi/json/GWTC-2.1-confident/{event_id}",
        f"https://gwosc.org/eventapi/json/event/{event_id}",
    ]
    cands = []
    for url in api_urls:
        try:
            r = requests.get(url, timeout=20)
            if not r.ok:
                continue
            ev_obj = next(iter(r.json().get("events", {}).values()))
            for s in ev_obj.get("strain", []):
                if str(s.get("detector", "")).upper() == det and str(s.get("format", "")).lower() == "hdf5":
                    dur = int(s.get("duration", 99999) or 99999)
                    sr = int(s.get("sampling_rate", 99999) or 99999)
                    cands.append((dur, sr, s["url"]))
            if any(c[0] == 32 for c in cands):
                break
        except Exception:
            continue
    if not cands:
        raise RuntimeError(f"No HDF5 strain URL found for {event_id} {det}")
    cands.sort(key=lambda x: (x[0], x[1]))
    dur, sr, pick = cands[0]
    print(f"  Downloading {dur}s {sr}Hz HDF5: {pick}", flush=True)
    resp = requests.get(pick, timeout=180)
    resp.raise_for_status()
    with h5py.File(io.BytesIO(resp.content), "r") as f:
        dset = f["strain/Strain"]
        vals = dset[()]
        t0 = float(dset.attrs["Xstart"])
        dt = float(dset.attrs["Xspacing"])
        fs = 1.0 / dt
    return vals, fs, t0


def whiten_and_bandpass(strain: np.ndarray, fs: float, flo: float, fhi: float) -> np.ndarray:
    """Whiten strain using Welch PSD and apply zero-phase Butterworth bandpass."""
    x = np.asarray(strain, dtype=np.float64)
    x = x - np.mean(x)
    # Remove NaNs if any
    if not np.all(np.isfinite(x)):
        med = np.nanmedian(x)
        x = np.where(np.isfinite(x), x, med)

    n = len(x)
    dt = 1.0 / fs
    nperseg = int(4 * fs)
    freqs_w, psd_w = signal.welch(x, fs=fs, nperseg=min(nperseg, n // 2), window="hann")
    freqs_fft = np.fft.rfftfreq(n, d=dt)
    psd_interp = np.interp(freqs_fft, freqs_w, psd_w)
    psd_interp = np.maximum(psd_interp, 1e-60)

    win = signal.windows.tukey(n, alpha=0.05)
    hf = np.fft.rfft(x * win)
    white_hf = hf / np.sqrt(psd_interp / (2.0 * dt))
    white = np.fft.irfft(white_hf, n=n)

    sos = signal.butter(4, [flo, fhi], btype="bandpass", fs=fs, output="sos")
    bp = signal.sosfiltfilt(sos, white)
    # Normalize by robust MAD away from edges
    core = bp[int(2 * fs) : -int(2 * fs)]
    mad = 1.4826 * np.median(np.abs(core - np.median(core)))
    return bp / max(mad, 1e-12)


def extract_window(bp: np.ndarray, t0: float, fs: float, t_center: float, half_dur: float = 0.125, n_out: int = 256):
    """Extract [t_center - half_dur, t_center + half_dur] resampled to n_out points."""
    i0 = int(round((t_center - half_dur - t0) * fs))
    i1 = int(round((t_center + half_dur - t0) * fs))
    seg = bp[max(0, i0) : min(len(bp), i1)]
    t_orig = np.linspace(-half_dur, half_dur, len(seg))
    t_new = np.linspace(-half_dur, half_dur, n_out)
    y_new = np.interp(t_new, t_orig, seg)
    return t_new, y_new


def fetch_event(ev: dict) -> dict:
    gps = ev["gps"]
    result = {
        "id": ev["id"],
        "gps": gps,
        "m1": ev["m1"],
        "m2": ev["m2"],
        "mf": ev["mf"],
        "mf_err": ev["mf_err"],
        "chif": ev["chif"],
        "chif_err": ev["chif_err"],
        "snr": ev["snr"],
        "dist_mpc": ev["dist_mpc"],
        "band": ev["band"],
        "desc": ev["desc"],
        "source": "GWOSC Open Data (real LIGO strain)",
        "detectors": {},
        "offsource": {},
    }
    for det in ev["detectors"]:
        print(f"Fetching {ev['id']} {det} around GPS {gps}...", flush=True)
        try:
            vals, fs, t0 = fetch_gwosc_32s_hdf5(ev["id"], det)
        except Exception as exc:
            print(f"  Warning: skipping {ev['id']} {det} ({exc})", flush=True)
            continue
        bp = whiten_and_bandpass(vals, fs, ev["band"][0], ev["band"][1])

        # Fine-center on peak envelope within +/- 0.04s of catalog GPS
        s0 = int(round((gps - 0.04 - t0) * fs))
        s1 = int(round((gps + 0.04 - t0) * fs))
        pk_local = s0 + int(np.argmax(np.abs(bp[s0:s1])))
        t_peak = t0 + pk_local / fs

        t_win, y_win = extract_window(bp, t0, fs, t_peak, half_dur=0.10, n_out=256)
        result["detectors"][det] = {
            "t_peak": round(t_peak, 6),
            "peak_sigma": round(float(np.max(np.abs(y_win))), 3),
            "t_rel": np.round(t_win, 6).tolist(),
            "strain_whitened": np.round(y_win, 5).tolist(),
        }

        # Real off-source LIGO noise control 8.5s earlier
        t_bg, y_bg = extract_window(bp, t0, fs, gps - 8.5, half_dur=0.10, n_out=256)
        result["offsource"][det] = {
            "t_center": round(gps - 8.5, 4),
            "peak_sigma": round(float(np.max(np.abs(y_bg))), 3),
            "t_rel": np.round(t_bg, 6).tolist(),
            "strain_whitened": np.round(y_bg, 5).tolist(),
        }
    return result


def main():
    catalog = []
    for ev in EVENTS:
        out_path = OUT_DIR / f"{ev['id']}.json"
        if out_path.exists():
            print(f"  Using cached {out_path}", flush=True)
            rec = json.loads(out_path.read_text(encoding="utf-8"))
            changed = False
            for k in ("mf_err", "chif_err"):
                if rec.get(k) != ev[k]:
                    rec[k] = ev[k]
                    changed = True
            missing_dets = [d for d in ev["detectors"] if d not in rec.get("detectors", {})]
            for det in missing_dets:
                print(f"  Fetching missing detector {ev['id']} {det}...", flush=True)
                try:
                    vals, fs, t0 = fetch_gwosc_32s_hdf5(ev["id"], det)
                    bp = whiten_and_bandpass(vals, fs, ev["band"][0], ev["band"][1])
                    gps = ev["gps"]
                    s0 = int(round((gps - 0.04 - t0) * fs))
                    s1 = int(round((gps + 0.04 - t0) * fs))
                    pk_local = s0 + int(np.argmax(np.abs(bp[s0:s1])))
                    t_peak = t0 + pk_local / fs
                    t_win, y_win = extract_window(bp, t0, fs, t_peak, half_dur=0.10, n_out=256)
                    rec["detectors"][det] = {
                        "t_peak": round(t_peak, 6),
                        "peak_sigma": round(float(np.max(np.abs(y_win))), 3),
                        "t_rel": np.round(t_win, 6).tolist(),
                        "strain_whitened": np.round(y_win, 5).tolist(),
                    }
                    t_bg, y_bg = extract_window(bp, t0, fs, gps - 8.5, half_dur=0.10, n_out=256)
                    rec["offsource"][det] = {
                        "t_center": round(gps - 8.5, 4),
                        "peak_sigma": round(float(np.max(np.abs(y_bg))), 3),
                        "t_rel": np.round(t_bg, 6).tolist(),
                        "strain_whitened": np.round(y_bg, 5).tolist(),
                    }
                    changed = True
                except Exception as exc:
                    print(f"  Warning: could not fetch {ev['id']} {det}: {exc}", flush=True)
            if changed:
                out_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        else:
            rec = fetch_event(ev)
            out_path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            print(
                f"  Saved {out_path} | H1 peak={rec['detectors']['H1']['peak_sigma']}σ, "
                f"L1 peak={rec['detectors']['L1']['peak_sigma']}σ",
                flush=True,
            )
        catalog.append(rec)

    (OUT_DIR / "catalog.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    print(f"Done! Saved {len(catalog)} real LIGO GWOSC events to {OUT_DIR}")


if __name__ == "__main__":
    main()
