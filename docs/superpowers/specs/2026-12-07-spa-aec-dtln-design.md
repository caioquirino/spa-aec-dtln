# spa-aec-dtln: design

Date: 2026-12-07
Status: draft, awaiting review. Implementation notes:
- The overrun counter is only logged (`aec.info` is `nullptr`).
- The factory name is `audio.aec` (`SPA_NAME_AEC`); `library.name` selects the file.
- The alignment probe was replaced by the plugin's own delay tracker.

## Goal

A PipeWire echo-cancellation backend, `libspa-aec-dtln.so`, that runs the
DTLN-aec neural model. It plugs into PipeWire's existing
`libpipewire-module-echo-cancel` as an alternative to `libspa-aec-webrtc`, so
people using loudspeakers on Linux get an echo canceller that keeps the
speaker's voice out of the mic without damaging their own voice during double
talk.

## Why

Measured on a real MV7+ setup with loudspeakers (recorded interruptions,
caller and user speaking at once):

- WebRTC AEC removes echo but strips the consonant bands of the user's voice
  during overlap: about -12 to -14 dB at 1-4 kHz, and worse after a neural
  denoiser. Speech becomes hard to understand.
- DTLN-aec (256 and 512) kept the same bands within about 1 dB in overlap
  tests and sounded clearly better to the user, at 5% (256) and 14% (512) of
  one CPU core.
- PipeWire's module documents only `aec/libspa-aec-webrtc` as a backend, and
  WebRTC's suppression strength is not tunable through it.

## Scope

In scope for v1:

- Mono echo cancellation using DTLN-aec models 128, 256 and 512.
- CPU inference through ONNX Runtime.
- Arbitrary PipeWire block sizes and common sample rates (resampled to 16 kHz).
- Automatic speaker-to-mic delay alignment.
- An Arch Linux package definition.

Out of scope for v1:

- NPU or GPU inference (planned as later work; see "Execution provider").
- Real multi-channel processing (see "Channels").
- Training or fine-tuning models.
- Noise suppression. Noise removal is a separate stage (for example HushMic or
  DeepFilterNet) placed after this plugin.

## Architecture

One shared library loaded by `module-echo-cancel` through
`library.name = aec/libspa-aec-dtln`. The module keeps owning routing, clocks
and the virtual source/sink nodes. The plugin supplies only the canceller.

Four units, each with one job:

1. **SPA shim** (`src/aec.cpp`). Implements `struct spa_audio_aec`
   (`init2`, `run`, `set_props`, `activate`, `deactivate`, `get_params`,
   `enum_props`). Holds no audio maths. Passes `rec` and `play` buffers to the
   engine and returns its output.
2. **Engine** (`src/dtln_engine.*`). The DTLN-aec loop: per 128-sample hop at
   16 kHz, take magnitude spectra of the mic and reference windows (512
   samples), run model part 1 to get a mask, apply it to the mic spectrum,
   inverse-transform, run model part 2 on the result plus the reference
   window, and overlap-add. Keeps the LSTM state tensors.
3. **Rate converter** (`src/resampler.*`). Converts mic and reference to
   16 kHz and the output back to the graph rate. Includes a FIFO that adapts
   PipeWire's arbitrary `n_samples` to the engine's fixed hop.
4. **Delay aligner** (`src/delay.*`). Estimates the speaker-to-mic delay by
   cross-correlation on a rolling window and delays the reference to match.
   Holds the last good estimate when the signal is too quiet to measure.

Data flow: `rec`, `play` -> downmix to mono -> resample to 16 kHz -> delay-align
the reference -> engine -> resample -> write to all output channels.

Added latency: about 24 ms from the model's window plus under 10 ms of
buffering. The plugin reports it through the `latency` field.

## Configuration

Passed through the module's `aec.args`:

| Key | Values | Default | Meaning |
|---|---|---|---|
| `dtln.model` | `128`, `256`, `512` | `512` | Model size |
| `dtln.threads` | integer | `1` | ONNX Runtime intra-op threads |
| `dtln.delay_ms` | `auto` or integer | `auto` | Fixed reference delay, or estimate it |
| `dtln.model_dir` | path | `/usr/share/spa-aec-dtln/models` | Where model files live |
| `dtln.provider` | `cpu` | `cpu` | Execution provider; only `cpu` supported in v1 |

Models are two ONNX files per size: `dtln_aec_<size>_1.onnx` and
`dtln_aec_<size>_2.onnx`.

## Channels

Mono only in v1. Mic channels are averaged to one. Playback reference channels
are averaged to one. The cleaned mono signal is written to every output channel.
The model is single-channel, so this is its natural shape.

Extension path: a multi-channel mic gets one engine instance per channel, each
with its own state (CPU cost scales by the channel count). Stereo speakers
whose left and right paths to the mic differ a lot remain an approximation with
a downmixed reference; this is a model limitation.

## Real-time behaviour

`run()` executes on PipeWire's audio thread and must not allocate, lock or do
I/O.

- All buffers and ONNX tensors are allocated at `init`. Inference uses
  pre-bound input and output tensors, so a hop does no heap work.
- ONNX Runtime runs with `dtln.threads = 1` by default. Measured model time on
  the development machine is about 0.4 ms (256) and 1.1 ms (512) per 8 ms hop.
- If a hop overruns its budget, the plugin passes the mic through unprocessed
  for that hop and increments an overrun counter. It never blocks. The counter
  is exposed in the plugin's info properties and written to the log.

## Errors

- Missing or unreadable model: `init` fails with a message naming the file and
  the model directory. The module refuses to load, so there is no silent
  fallback to no cancellation.
- Unsupported sample rate or channel layout: rejected at `init` with a message.
- Delay estimate unreliable (silence, no correlation peak): keep the last good
  delay and do not jump.

## Testing

Three layers:

1. **Unit tests** for isolated parts: resampler round trip and aliasing, STFT
   with overlap-add reconstruction, and the delay estimator on synthetic echoes
   with known delays.
2. **Golden test.** The engine's output on recorded mic and reference signals,
   compared with the original TFLite model's output. The bar is about -58 dB
   error, the figure measured in the ONNX conversion spike (the ONNX models
   match TFLite to a maximum sample difference of 1.4e-3 against a signal peak
   of 0.35 over 62 s of real recording).
3. **Integration benchmark.** Load the plugin into a real echo-cancel instance
   and run the double-talk benchmark: per-band change of the user's voice,
   caller leak and echo removal, on recorded interruptions. Recordings and
   scripts live in the repo so others can reproduce it. This is a local test;
   it needs audio hardware.

CI runs layers 1 and 2 only. In practice CI runs the model-free unit tests only: the engine and
golden tests need ONNX Runtime and the converted models, and run locally.

## Models and licence

- **Project licence:** MIT, matching DTLN-aec and ONNX Runtime.
- **Models are built, not committed.** `tools/convert_models.py` downloads the
  upstream DTLN-aec TFLite files and converts them to ONNX (the procedure used
  in the spike: `tf2onnx --tflite ... --opset 17`, in an isolated Python 3.12
  environment). Converted models are git-ignored.
- **Open question.** DTLN-aec's README states that the code is MIT-licensed. It
  does not state a separate licence for the trained weights. Before any public
  release or package ships converted weights, ask the upstream author (for
  example through a GitHub issue). Until answered, builds on the developer's
  machine convert locally and no package distributes the models.

## Packaging

- meson installs `libspa-aec-dtln.so` into PipeWire's SPA plugin directory
  (alongside `libspa-aec-webrtc.so`) and models into
  `/usr/share/spa-aec-dtln/models/`.
- Dependencies: `pipewire` (SPA headers), `onnxruntime-cpu`.
- An Arch PKGBUILD lives in the repo. An AUR submission waits for the licence
  answer.
- README documents the echo-cancel config and the benchmark results.

## Execution provider

CPU by default. A GPU is a poor fit for this workload: the model is small, runs
once per 8 ms hop at batch size 1, the LSTM does not parallelise, GPU
synchronisation is not real-time safe on the audio thread, and keeping an
iGPU awake costs power. The NPU is the sensible accelerator in principle but
Linux support for it is not mature enough to depend on.

`dtln.provider` (`cpu`, `auto`, `cuda`, `tensorrt`, `openvino`) selects an ONNX
Runtime execution provider anyway, so it can be tried and measured. An explicit
provider that fails to load fails init; only `auto` (CUDA, then CPU) falls back.
Measured on an RTX 5080 with `onnxruntime-cuda` 1.32, DTLN 512, per hop: CPU
mean 401 us, CUDA mean 384 us (p99 484 vs 524 us) against an 8000 us budget, with
output matching to 8e-7 relative RMS. So CUDA gives no speedup here and the
default stays `cpu`. `tests/test_provider.cpp` reproduces this
(`DTLN_BENCH=1`, `-Dtest_providers=cuda`).

## Risks and open items

- **Reference alignment is unknown.** It is not yet known whether
  `module-echo-cancel` already aligns the reference to the mic before calling
  the plugin. This is checked first (step 2), and decides how much the delay
  aligner matters.
- **Weights licence** (above).
- **Bandwidth.** The models run at 16 kHz, so output is limited to 8 kHz.
  Acceptable for calls; revisit if a full-band model becomes available.
- **Validation is by measurement and by the author's listening.** The
  benchmark scores the spectral damage and echo leak; it does not replace
  listening tests with real voices and rooms. Results so far come from one
  speaker, one room and one microphone (a Shure MV7+).

## Order of work

1. Scaffold: repo, meson, licence, CI running the unit tests.
2. Alignment spike: determine whether the module aligns mic and reference.
3. Engine and golden test as a plain library, without PipeWire.
4. SPA shim; load in PipeWire and use it in the live echo-cancel config.
5. Delay aligner and robustness (overrun bypass, error handling).
6. Benchmark and documentation.
7. Packaging and release (PKGBUILD, licence outreach, public repo).

Follow-ups tracked separately: a chezmoi setup for the full chain (this plugin,
HushMic, microphone priority rules), and NPU inference.
