#!/usr/bin/env python3
"""Download the upstream DTLN-aec TFLite models and convert them to ONNX.

usage: convert_models.py [--out models] [--sizes 128 256 512]

Run inside the isolated environment:
  uv venv --python 3.12 .venv-convert
  uv pip install --python .venv-convert/bin/python -r tools/requirements-convert.txt
  .venv-convert/bin/python tools/convert_models.py
"""
import argparse, hashlib, os, subprocess, sys, urllib.request

BASE = "https://raw.githubusercontent.com/breizhn/DTLN-aec/9d24e128b4f409db18227b8babb343016625921f/pretrained_models/"

# Pinned upstream commit (see BASE) and the sha256 of each downloaded .tflite.
SHA256 = {
    "dtln_aec_128_1": "8d241b3a732af8ca140b2e30043e56a6c3c7800c46e22c26f4eea2f70974ad1e",
    "dtln_aec_128_2": "350bb01a1152ae3cabe09fe5e868ef2f7d8b988a9f22aae44f140195f6493126",
    "dtln_aec_256_1": "4a3a588b69fd79d837bc068b579a26faa92cac39dddbb00001d2dc1c3d869d60",
    "dtln_aec_256_2": "fa2590243aad1bf893c5be45b20709e8c50feec65e3604d1d52bae6eeddc23d3",
    "dtln_aec_512_1": "569f7c3cfac96b1e093229c3ca10b5d892f5b1906105b644e457f8245b4f7383",
    "dtln_aec_512_2": "fb423d867ab25d5f4716bd369c7126b6c84926175c019b832e71bf21de0e9907",
}


def verify(path, name):
    h = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if h != SHA256[name]:
        sys.exit(f"sha256 mismatch for {path}: got {h}, expected {SHA256[name]}")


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
        verify(tfl, name)
        if not os.path.exists(onx):
            print("converting", name)
            subprocess.run([sys.executable, "-m", "tf2onnx.convert", "--tflite", tfl,
                            "--output", onx, "--opset", "17"], check=True)
print("done:", a.out)
