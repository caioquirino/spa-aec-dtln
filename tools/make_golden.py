#!/usr/bin/env python3
"""Generate deterministic golden vectors by running the original TFLite model.

usage: make_golden.py [--models models] [--out golden] [--size 512]

The loop mirrors upstream run_aec.py but WITHOUT padding and with zero initial states,
which is exactly what the C++ engine does hop by hop.
"""
import argparse, os
import numpy as np
import tensorflow as tf

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="models")
ap.add_argument("--out", default="golden")
ap.add_argument("--size", default="512")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

BL, BS, FS, SECONDS = 512, 128, 16000, 10
rng = np.random.default_rng(1234)
n = (FS * SECONDS // BS) * BS

def speechlike(n, seed):
    r = np.random.default_rng(seed)
    x = r.standard_normal(n)
    # syllabic envelope and a crude low-pass so it is band-limited like speech
    env = np.abs(np.convolve(r.standard_normal(n), np.ones(1600) / 1600, mode="same"))
    env = env / env.max()
    x = np.convolve(x, np.ones(3) / 3, mode="same")
    return (0.4 * env * x).astype(np.float32)

ref = speechlike(n, 1)
echo = np.concatenate((np.zeros(640), ref[:-640])) * 0.5          # 40 ms echo path
mic = (echo + 0.3 * speechlike(n, 2)).astype(np.float32)

def load(part):
    i = tf.lite.Interpreter(model_path=os.path.join(a.models, "tflite", f"dtln_aec_{a.size}_{part}.tflite"))
    i.allocate_tensors()
    return i, i.get_input_details(), i.get_output_details()

i1, d1i, d1o = load(1)
i2, d2i, d2o = load(2)
s1 = np.zeros(d1i[1]["shape"], np.float32)
s2 = np.zeros(d2i[1]["shape"], np.float32)
ib = np.zeros(BL, np.float32); lb = np.zeros(BL, np.float32); ob = np.zeros(BL, np.float32)
out = np.zeros(n, np.float32)
for k in range(n // BS):
    ib[:-BS] = ib[BS:]; ib[-BS:] = mic[k * BS:(k + 1) * BS]
    lb[:-BS] = lb[BS:]; lb[-BS:] = ref[k * BS:(k + 1) * BS]
    F = np.fft.rfft(ib).astype("complex64")
    m = np.abs(F).reshape(1, 1, -1).astype("float32")
    lm = np.abs(np.fft.rfft(lb)).reshape(1, 1, -1).astype("float32")
    i1.set_tensor(d1i[0]["index"], m); i1.set_tensor(d1i[2]["index"], lm)
    i1.set_tensor(d1i[1]["index"], s1); i1.invoke()
    mask = i1.get_tensor(d1o[0]["index"]); s1 = i1.get_tensor(d1o[1]["index"])
    est = np.fft.irfft(F * mask).reshape(1, 1, -1).astype("float32")
    i2.set_tensor(d2i[1]["index"], s2); i2.set_tensor(d2i[0]["index"], est)
    i2.set_tensor(d2i[2]["index"], lb.reshape(1, 1, -1).astype("float32")); i2.invoke()
    blk = i2.get_tensor(d2o[0]["index"]); s2 = i2.get_tensor(d2o[1]["index"])
    ob[:-BS] = ob[BS:]; ob[-BS:] = 0; ob += np.squeeze(blk)
    out[k * BS:(k + 1) * BS] = ob[:BS]

mic.tofile(os.path.join(a.out, "mic.f32"))
ref.tofile(os.path.join(a.out, "ref.f32"))
out.tofile(os.path.join(a.out, "out.f32"))
print(f"wrote {n} samples to {a.out}/ (mic.f32, ref.f32, out.f32), peak out {np.abs(out).max():.3f}")
