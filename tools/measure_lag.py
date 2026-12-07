#!/usr/bin/env python3
"""Measure the lag between rec.f32 (mic) and play.f32 (reference) dumped by the probe.

usage: measure_lag.py PROBE_DIR
Prints the lag (ms) at which rec best matches play: rec[t] ~ play[t - lag].
"""
import re, sys
import numpy as np
from scipy.signal import correlate

d = sys.argv[1]
info = dict(kv.split("=") for kv in open(f"{d}/info.txt").read().split())
rate = int(info["rate"])
rec = np.fromfile(f"{d}/rec.f32", dtype=np.float32)
play = np.fromfile(f"{d}/play.f32", dtype=np.float32)
n = min(len(rec), len(play))
rec, play = rec[:n], play[:n]
# GCC-PHAT over the whole recording
N = 1 << int(np.ceil(np.log2(2 * n)))
X, Y = np.fft.rfft(rec, N), np.fft.rfft(play, N)
R = X * np.conj(Y)
R /= np.maximum(np.abs(R), 1e-12)
r = np.fft.irfft(R, N)
r = np.concatenate((r[-N // 2:], r[:N // 2]))
mid = N // 2
lags = np.arange(-N // 2, N // 2)
k = int(np.argmax(np.abs(r[mid - rate // 2: mid + rate // 2]))) + mid - rate // 2
print(f"rate {rate} Hz, {n / rate:.1f} s analysed")
print(f"lag = {lags[k]} samples = {1000.0 * lags[k] / rate:.1f} ms  (peak {abs(r[k]):.3f}, "
      f"median {np.median(np.abs(r)):.5f})")
