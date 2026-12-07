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
core, DTLN 256 8.3 %, WebRTC 3.3 %. Latency is about 24 ms from the model
plus about 23 ms of buffering.

## Licence of the model weights

The code is MIT. The DTLN-aec weights are converted from the upstream pretrained TFLite files
(<https://github.com/breizhn/DTLN-aec>), whose repository states MIT for the code; whether that
covers the weights and their redistribution as ONNX is an open question
(`docs/licence-question.md`). The models are therefore downloaded and converted by you at install
time and not shipped in this repository.

## How it was validated

`bench/` contains the double-talk benchmark: synthetic voices through real loudspeakers and
microphone, WebRTC vs DTLN 512 vs DTLN 256, with a quiet-room control for contamination (see
`bench/README.md`). Results from the last run (caller at -31 dBFS, one run per engine; the median
dB change of the near-end voice per band is relative to the overall gain, which was -6.0 dB for
all engines, i.e. a path gain unrelated to the engine):

| engine | 0.1-0.5k | 0.5-1k | 1-2k | 2-4k | 4-8k | distortion | echo cut caller-only before / after your speech |
|---|---|---|---|---|---|---|---|
| WebRTC | -0.8 | -0.2 | +0.1 | +0.1 | 0.0 | 3.3 dB | 25.8 / 7.7 dB |
| DTLN 512 | 0.0 | 0.0 | -0.1 | -0.1 | -0.2 | 1.8 dB | 34.9 / 22.4 dB |
| DTLN 256 | +0.1 | -0.0 | -0.1 | -0.2 | -0.5 | 1.8 dB | 35.5 / 17.4 dB |

In this run both engines left the near-end voice spectrum in the overlap essentially intact
(within 1 dB per band); the earlier design-phase observation that WebRTC loses about 10 dB in the
1-4 kHz overlap was not reproduced with synthetic voices at this lower level. DTLN's measured
advantages here are lower spectral distortion and much better echo suppression after the near-end
speech. This is a single run on one machine, not a statistical result.
