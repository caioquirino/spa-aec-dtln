#!/usr/bin/env python3
"""Score double-talk trials.

usage: score.py STIM_DIR TRIAL.aec.wav [...]          (TRIAL.raw.wav must sit next to each)
       score.py --control STIM_DIR CONTROL.raw.wav TRIAL.raw.wav [...]   contamination check

Per trial it prints, for the near-end voice (near.wav, located in the output by cross-correlation):
  band change   median dB change of your voice per band, over frames where it is clearly active
  distortion    mean |band change - overall gain| over the 32 log bands, active frames (lower is better)
  pause leak    level in your pauses minus level in your speech (lower is better)
  echo cut      caller-only segments before/after your speech: raw level minus output level (higher is better)
"""
import sys, wave, numpy as np
from scipy.signal import correlate, resample_poly, stft

S = 48000
EDGES = np.geomspace(100, 8000, 33)
BANDS = [(100, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]

def load(p):
    w = wave.open(p); sr = w.getframerate(); ch = w.getnchannels(); sw = w.getsampwidth()
    a = np.frombuffer(w.readframes(w.getnframes()), {2: np.int16, 4: np.int32}[sw]).astype(float)
    a = a.reshape(-1, ch)
    # Use the loudest channel, not the mean: a source that lands on one channel only would be
    # halved by averaging.
    a = a[:, np.argmax((a ** 2).sum(0))] / float(2 ** (8 * sw - 1)); w.close()
    return resample_poly(a, S, sr) if sr != S else a

def rms_db(x):
    return -120.0 if len(x) == 0 else 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)

def lag_of(x, ref, lo, hi):
    """Offset (samples) of ref inside x, searched in [lo, hi)."""
    seg = x[lo:hi + len(ref)]
    c = correlate(seg, ref, "valid", method="fft")
    return lo + int(np.argmax(np.abs(c)))

def power(x, nb=None):
    f, t, Z = stft(x, fs=S, nperseg=1536, noverlap=1152, boundary=None)
    return f, np.abs(Z) ** 2

def logbands(x):
    f, P = power(x)
    B = np.stack([P[(f >= EDGES[i]) & (f < EDGES[i + 1])].sum(0) for i in range(32)])
    return 10 * np.log10(B + 1e-12)

def coarse(x):
    f, P = power(x)
    return 10 * np.log10(np.stack([P[(f >= a) & (f < b)].sum(0) for a, b in BANDS]) + 1e-12)

def score(stim, aec_path):
    near = load(f"{stim}/near.wav"); n = len(near)
    raw = load(aec_path.replace(".aec.wav", ".raw.wav")); out = load(aec_path)
    lo = lag_of(out, near, 6 * S, 20 * S)          # near start in the processed tap
    tn = lag_of(raw, near, 6 * S, 20 * S)          # near start in the unprocessed mix
    sh = lo - tn
    o = out[lo:lo + n]
    Ln, Lo = logbands(near), logbands(o)
    m = min(Ln.shape[1], Lo.shape[1]); Ln, Lo = Ln[:, :m], Lo[:, :m]
    en = 10 * np.log10((10 ** (Ln / 10)).sum(0)); eo = 10 * np.log10((10 ** (Lo / 10)).sum(0))
    act = en > en.max() - 25; pau = en < en.max() - 40
    g = np.median((Lo - Ln)[:, act]); lsd = np.mean(np.abs((Lo - Ln - g)[:, act]))
    leak = (np.mean(eo[pau]) - np.mean(eo[act])) if pau.any() else float("nan")
    Cn, Co = coarse(near)[:, :m], coarse(o)[:, :m]
    band = np.median((Co - Cn)[:, act], axis=1)
    pre = slice(tn - int(2.8 * S), tn - int(0.3 * S))
    post = slice(tn + n + int(0.5 * S), tn + n + int(3.0 * S))
    sl = lambda s: slice(s.start + sh, s.stop + sh)
    return dict(bands=band, gain=g, lsd=lsd, leak=leak, shift_ms=sh / 48.0,
                echo_pre=rms_db(raw[pre]) - rms_db(out[sl(pre)]),
                echo_post=rms_db(raw[post]) - rms_db(out[sl(post)]))

def leadin_db(path):   # recording starts, 3 s pass before the caller starts
    return rms_db(load(path)[int(1.0 * S):int(2.8 * S)])

def main(a):
    if a and a[0] == "--control":
        ctl = load(a[2]); cdb = leadin_db(a[2])
        print(f"control RMS {cdb:.1f} dBFS (quiet room, same window; {len(ctl)/S:.0f} s recorded)")
        for p in a[3:]:
            d = leadin_db(p); flag = "CONTAMINATED" if d > cdb + 6 else "ok"
            print(f"{p:<40} lead-in {d:6.1f} dBFS ({d - cdb:+5.1f} dB vs control) {flag}")
        return
    stim, files = a[0], a[1:]
    hdr = "  ".join(f"{lo/1000:g}-{hi/1000:g}k" .rjust(8) for lo, hi in BANDS)
    print(f"{'trial':<14}{hdr}  {'gain':>6}{'distort':>9}{'leak':>7}{'echo cut pre/post':>20}")
    for p in files:
        d = score(stim, p)
        b = "  ".join(f"{v:+7.1f} " for v in d["bands"])
        print(f"{p.split('/')[-1].replace('.aec.wav',''):<14}{b}  {d['gain']:+6.1f}{d['lsd']:8.1f}{d['leak']:7.1f}"
              f"{d['echo_pre']:11.1f} /{d['echo_post']:5.1f} dB")
    print("bands: median dB change of the near-end voice during double talk (0 = untouched); "
          "gain/distort/leak in dB; echo cut in dB")

if __name__ == "__main__":
    main(sys.argv[1:])
