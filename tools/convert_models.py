#!/usr/bin/env python3
"""Download the upstream DTLN-aec TFLite models and convert them to ONNX.

usage: convert_models.py [--out models] [--sizes 128 256 512]

Run inside the isolated environment:
  uv venv --python 3.12 .venv-convert
  uv pip install --python .venv-convert/bin/python -r tools/requirements-convert.txt
  .venv-convert/bin/python tools/convert_models.py
"""
import argparse, os, subprocess, sys, urllib.request

BASE = "https://raw.githubusercontent.com/breizhn/DTLN-aec/main/pretrained_models/"

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="models")
ap.add_argument("--sizes", nargs="+", default=["128", "256", "512"])
a = ap.parse_args()

os.makedirs(os.path.join(a.out, "tflite"), exist_ok=True)
for size in a.sizes:
    for part in ("1", "2"):
        name = f"dtln_aec_{size}_{part}"
        tfl = os.path.join(a.out, "tflite", name + ".tflite")
        onx = os.path.join(a.out, name + ".onnx")
        if not os.path.exists(tfl):
            print("downloading", name)
            urllib.request.urlretrieve(BASE + name + ".tflite", tfl)
        if not os.path.exists(onx):
            print("converting", name)
            subprocess.run([sys.executable, "-m", "tf2onnx.convert", "--tflite", tfl,
                            "--output", onx, "--opset", "17"], check=True)
print("done:", a.out)
