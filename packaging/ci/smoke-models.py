#!/usr/bin/env python3
"""Load every converted ONNX model and check the interface the C++ engine binds to:
three inputs (one rank-4 LSTM state, two others [signal, loopback]) and two outputs.
usage: smoke-models.py <models-dir>   (run with the venv python that has onnxruntime)"""
import sys
import onnxruntime as ort

d = sys.argv[1]
bad = 0
for size in (128, 256, 512):
    for part in (1, 2):
        path = f"{d}/dtln_aec_{size}_{part}.onnx"
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        ins, outs = s.get_inputs(), s.get_outputs()
        ranks = sorted(len(i.shape) for i in ins)
        ok = len(ins) == 3 and ranks.count(4) == 1 and len(outs) == 2
        print(("ok  " if ok else "FAIL"), path, [(i.name, i.shape) for i in ins], [o.name for o in outs])
        bad += not ok
sys.exit(1 if bad else 0)
