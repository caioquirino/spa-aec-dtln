# spa-aec-dtln

A PipeWire echo-cancel plugin (SPA `audio.aec` factory) that runs the DTLN-aec neural echo
canceller through ONNX Runtime. It is loaded by `libpipewire-module-echo-cancel` like the built-in
WebRTC engine, and is meant for calls where you talk while the other person is still talking
(double talk) without your voice being damaged.

## Use

```
context.modules = [
  { name = libpipewire-module-echo-cancel
    args = {
      library.name = aec/libspa-aec-dtln
      aec.args = { dtln.model = 512 }
      # capture.props / source.props / sink.props / playback.props as usual
    }
  }
]
```

## Install

```
uv venv --python 3.12 .venv-convert
uv pip install --python .venv-convert/bin/python -r tools/requirements-convert.txt
.venv-convert/bin/python tools/convert_models.py      # downloads TFLite models, writes ONNX to models/
meson setup build --prefix=/usr
meson compile -C build
sudo meson install -C build
```

Arch Linux: see `packaging/arch/PKGBUILD`. The default model directory is `<prefix>/share/spa-aec-dtln/models`.

## Configuration (`aec.args`)

| key | values | default | meaning |
|---|---|---|---|
| `dtln.model` | `128`, `256`, `512` | `512` | model size (bigger = better, more CPU) |
| `dtln.threads` | 1-64 | `1` | ONNX Runtime threads |
| `dtln.delay_ms` | `auto` or 0-1000 | `auto` | reference-to-mic delay; `auto` tracks it at run time |
| `dtln.model_dir` | path | `<prefix>/share/spa-aec-dtln/models` | where the `.onnx` files are |
| `dtln.provider` | `cpu` | `cpu` | execution provider (only CPU) |

When unloading, the plugin logs `closing, N overrun hops, M underrun samples` at info level.

## Cost

Measured on the benchmark host (AMD Ryzen AI 7 PRO 360, PipeWire 1.6.12), whole `pw-cli` host
process, single DTLN thread, steady state during double talk, 15 s window: DTLN 512 18.7 % of one
core, DTLN 256 8.3 %, WebRTC 3.3 %. A later run with the corrected harness measured much higher
figures for the same host process (DTLN 512 39.4 %, DTLN 256 12.9 %, WebRTC 2.7 %; the process
includes everything the `pw-cli` host runs), so treat the cost as varying by run. The isolated
engine benchmark showed about 1.5 ms per 8 ms hop for DTLN 512 (about 19 % of the budget, single
thread).

Latency: the model itself adds 24 ms and the processor primes its output with 1024 samples at
48 kHz (about 21 ms); the echo-cancel module adds its own block buffering on top. The total has
not yet been measured end to end. The plugin leaves `aec.latency` unset, so the module uses the
graph's block size.

## Licence of the model weights

The code is MIT. The DTLN-aec weights are converted from the upstream pretrained TFLite files
(<https://github.com/breizhn/DTLN-aec>), whose repository states MIT for the code; whether that
covers the weights and their redistribution as ONNX is an open question
(`docs/licence-question.md`). The models are therefore downloaded and converted by you at install
time and not shipped in this repository.

## How it was validated

`bench/` contains the double-talk benchmark: synthetic voices through real loudspeakers and
microphone, WebRTC vs DTLN 512 vs DTLN 256, with a quiet-room control for contamination (see
`bench/README.md`). Results below are single runs per engine, with synthetic voices, in one room
with one microphone, at a moderate speaker level; the control floor was -89.7 dBFS and the
lead-in contamination checks were ok. Scores are the change of the near-end voice during double
talk per band (dB, 0 = untouched):

| engine | 0.1-0.5k | 0.5-1k | 1-2k | 2-4k | 4-8k | gain | distortion | caller leak | echo cut before / after your speech |
|---|---|---|---|---|---|---|---|---|---|
| WebRTC | -1.3 | -0.6 | -1.4 | -2.9 | -4.3 | -1.2 dB | 6.8 dB | -48.8 dB | 31.2 / 30.5 dB |
| DTLN 512 | -0.0 | -0.1 | -0.2 | -0.3 | -0.3 | -0.1 dB | 5.8 dB | -41.0 dB | 27.5 / 16.3 dB |
| DTLN 256 | -0.0 | -0.1 | -0.2 | -0.1 | -0.3 | -0.1 dB | 1.2 dB | -38.8 dB | 7.2 / 8.1 dB |

What this run shows: WebRTC attenuated the near-end voice during double talk progressively with
frequency (-2.9 dB at 2-4 kHz, -4.3 dB at 4-8 kHz), while DTLN left it essentially untouched
(0.3 dB or less). That agrees in direction with an earlier recording-based finding, which was
larger at a louder speaker level. In this run WebRTC removed more of the caller's echo (leak
-48.8 dB against -41.0 and -38.8 dB; echo cut 31 / 30 dB against 27.5 / 16.3 dB for DTLN 512 and
7.2 / 8.1 dB for DTLN 256), so DTLN traded some echo suppression for keeping the user's voice
intact. DTLN's demonstrated benefit is voice preservation in the overlap; its echo suppression
was not better in this test.

Caveats:
- The DTLN 256 echo cut (about 7 dB) is anomalously low compared with an earlier run and is
  unexplained; it needs more runs. Also, the contamination file for that trial holds only the
  control line (no lead-in check result was recorded for it), so its lead-in check did not run.
- Distortion figures vary a lot between runs (WebRTC scored 8.8, 3.3 and 6.8 dB in different
  runs), so no conclusion should be drawn from them.
- Host-process CPU is given under Cost above; the DTLN 512 figure was higher in this run than
  in the earlier one.
- Plugin logs for DTLN 512 and DTLN 256 report 0 overrun hops and 0 underrun samples.
- Total end-to-end latency has not yet been measured.
