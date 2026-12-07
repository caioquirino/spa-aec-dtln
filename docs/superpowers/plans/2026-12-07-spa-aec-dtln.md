# spa-aec-dtln Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A PipeWire echo-cancel backend, `libspa-aec-dtln.so`, that runs the DTLN-aec neural model through ONNX Runtime and plugs into `libpipewire-module-echo-cancel` via `library.name = aec/libspa-aec-dtln`.

**Architecture:** A C++17 core library (FFT, polyphase resampler, GCC-PHAT delay tracker, FIFO/hop adapter) with no PipeWire dependency, an ONNX-backed DTLN engine behind a small `HopProcessor` interface, and a thin SPA shim that implements `spa_audio_aec`. The core is unit-tested without audio hardware; the engine is checked against TFLite golden vectors; the plugin is validated against a double-talk benchmark on real audio.

**Tech Stack:** C++17, meson/ninja, ONNX Runtime (`libonnxruntime`, CPU), PipeWire SPA headers (`libspa-0.2`), Python 3.12 + TensorFlow 2.16 + tf2onnx only for the one-off model conversion and golden-vector tools.

**Spec:** `docs/superpowers/specs/2026-12-07-spa-aec-dtln-design.md`

## Global Constraints

- Language and build: C++17, meson. Project licence: MIT.
- Inference: ONNX Runtime, CPU provider only in v1. `dtln.provider` accepts only `cpu`.
- Models: DTLN-aec sizes `128`, `256`, `512` (default `512`); two ONNX files per size named `dtln_aec_<size>_1.onnx` and `dtln_aec_<size>_2.onnx`, installed in `/usr/share/spa-aec-dtln/models/`. Models are built by `tools/convert_models.py` and are NOT committed (git-ignored) until the weights' licence is confirmed upstream.
- Model I/O: 16 kHz, hop 128 samples, block 512 samples, 257 magnitude bins, rectangular window (exactly as upstream `run_aec.py`).
- Channels: mono only in v1. Mic channels averaged to one, playback channels averaged to one, output written to every output channel.
- Config keys (module `aec.args`): `dtln.model` (`128|256|512`, default `512`), `dtln.threads` (integer, default `1`), `dtln.delay_ms` (`auto` or integer, default `auto`), `dtln.model_dir` (default `/usr/share/spa-aec-dtln/models`), `dtln.provider` (`cpu`, default `cpu`).
- Real-time: `run()` must not allocate, lock or do I/O. All buffers and tensors are allocated at init. On a hop overrun the plugin passes the (time-aligned) mic through for that hop and increments an overrun counter; it never blocks.
- Errors: missing/unreadable model fails `init` with a message naming the file and directory; unsupported sample rate or channel layout is rejected at `init`; an unreliable delay estimate keeps the last good delay.
- SPA factory name: `spa.aec.dtln`; installed to `<libspa plugindir>/aec/libspa-aec-dtln.so`.
- Latency: about 24 ms model window plus under 10 ms buffering.
- Do not commit recordings of anyone's voice. Benchmark audio is synthetic.

## File Structure

```
meson.build, meson_options.txt, LICENSE, README.md, .gitignore
src/fft.hpp, src/fft.cpp                 radix-2 complex FFT + real helpers
src/resampler.hpp, src/resampler.cpp     streaming rational polyphase resampler
src/fifo.hpp                             fixed-capacity float FIFO (drops oldest on overflow)
src/delay.hpp, src/delay.cpp             GccPhat, DelayTracker, RefDelay
src/hop_processor.hpp                    abstract 128-sample hop processor
src/processor.hpp, src/processor.cpp     AecProcessor: resample, align, run hops, bypass on overrun
src/config.hpp, src/config.cpp           aec.args parsing and validation
src/dtln_engine.hpp, src/dtln_engine.cpp ONNX DTLN-aec HopProcessor
src/aec_plugin.cpp                       SPA shim (spa_audio_aec)
tests/check.hpp, tests/test_*.cpp, tests/meson.build
tools/convert_models.py, tools/make_golden.py, tools/requirements-convert.txt, tools/measure_lag.py
bench/                                   double-talk benchmark (Task 9)
packaging/arch/PKGBUILD, .github/workflows/ci.yml
docs/alignment.md                        result of the alignment probe (Task 2)
```

Each source file has one responsibility. `src/*` except `aec_plugin.cpp` and `dtln_engine.cpp` has no PipeWire or ONNX dependency.

---

### Task 1: Scaffold and FFT

**Files:**
- Create: `meson.build`, `meson_options.txt`, `LICENSE`, `.gitignore`, `src/fft.hpp`, `src/fft.cpp`, `tests/check.hpp`, `tests/meson.build`, `tests/test_fft.cpp`

**Interfaces:**
- Produces: `dtln::cf` (`std::complex<float>`); `class dtln::Fft { explicit Fft(size_t n); size_t size() const; void forward(cf*) const; void inverse(cf*) const; void rfft(const float* in, cf* out); void irfft(const cf* in, float* out); }`. `rfft` reads `n` reals and writes `n/2+1` bins; `irfft` reads `n/2+1` bins and writes `n` reals; `forward` is unscaled, `inverse` is scaled by `1/n`. `rfft`/`irfft` use an internal scratch buffer, so one `Fft` object must not be used from two threads.
- Produces: test macros in `tests/check.hpp`: `CHECK(cond)`, `CHECK_NEAR(a, b, tol)`, `SKIP(msg)` (exit code 77).

- [ ] **Step 1: Create the scaffold files**

`LICENSE`:
```
MIT License

Copyright (c) 2026 Caio Quirino

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

`.gitignore`:
```
/build/
/models/
/golden/
*.onnx
*.tflite
*.f32
__pycache__/
.venv*/
```

`meson_options.txt`:
```meson
option('engine', type: 'feature', value: 'auto',
       description: 'Build the ONNX Runtime DTLN engine')
option('plugin', type: 'feature', value: 'auto',
       description: 'Build the SPA plugin (needs libspa-0.2)')
option('test_model_dir', type: 'string', value: '',
       description: 'Directory with converted ONNX models, enables the golden test')
option('test_golden_dir', type: 'string', value: '',
       description: 'Directory with golden vectors from tools/make_golden.py')
```

`meson.build`:
```meson
project('spa-aec-dtln', 'cpp',
  version: '0.1.0',
  license: 'MIT',
  meson_version: '>=1.0',
  default_options: ['cpp_std=c++17', 'warning_level=2', 'buildtype=release',
                    'b_ndebug=if-release'])

threads = dependency('threads')
inc = include_directories('src')

core_sources = files(
  'src/fft.cpp',
)
core = static_library('dtln_core', core_sources,
  include_directories: inc, dependencies: threads, pic: true)
core_dep = declare_dependency(link_with: core, include_directories: inc,
  dependencies: threads)

subdir('tests')
```

`tests/check.hpp`:
```cpp
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CHECK(cond)                                                             \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                   \
  do {                                                                          \
    double _a = (a), _b = (b);                                                  \
    if (!(std::fabs(_a - _b) <= (tol))) {                                       \
      std::fprintf(stderr, "%s:%d: CHECK_NEAR failed: %s=%g vs %s=%g (tol %g)\n", \
                   __FILE__, __LINE__, #a, _a, #b, _b, double(tol));            \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

#define SKIP(msg)                                \
  do {                                           \
    std::fprintf(stderr, "SKIP: %s\n", msg);     \
    std::exit(77);                               \
  } while (0)
```

`tests/meson.build`:
```meson
unit_tests = ['fft']

foreach t : unit_tests
  exe = executable('test_' + t, 'test_' + t + '.cpp',
    include_directories: inc, dependencies: core_dep)
  test(t, exe)
endforeach
```

- [ ] **Step 2: Write the failing test** `tests/test_fft.cpp`

```cpp
#include <cmath>
#include <random>
#include <vector>

#include "check.hpp"
#include "fft.hpp"

using dtln::cf;

int main() {
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> d(-1.f, 1.f);

  // 1. rfft matches a naive DFT.
  {
    const size_t n = 16;
    std::vector<float> x(n);
    for (auto& v : x) v = d(rng);
    dtln::Fft fft(n);
    std::vector<cf> got(n / 2 + 1);
    fft.rfft(x.data(), got.data());
    for (size_t k = 0; k <= n / 2; ++k) {
      std::complex<double> want = 0;
      for (size_t t = 0; t < n; ++t)
        want += double(x[t]) * std::polar(1.0, -2.0 * M_PI * double(k * t) / double(n));
      CHECK_NEAR(got[k].real(), want.real(), 1e-4);
      CHECK_NEAR(got[k].imag(), want.imag(), 1e-4);
    }
  }

  // 2. irfft(rfft(x)) == x for the DTLN block size.
  {
    const size_t n = 512;
    std::vector<float> x(n), y(n);
    for (auto& v : x) v = d(rng);
    dtln::Fft fft(n);
    std::vector<cf> spec(n / 2 + 1);
    fft.rfft(x.data(), spec.data());
    fft.irfft(spec.data(), y.data());
    for (size_t i = 0; i < n; ++i) CHECK_NEAR(x[i], y[i], 1e-5);
  }

  // 3. Non power-of-two sizes are rejected.
  {
    bool threw = false;
    try { dtln::Fft bad(100); } catch (const std::invalid_argument&) { threw = true; }
    CHECK(threw);
  }
  return 0;
}
```

- [ ] **Step 3: Run it to verify it fails**

Run: `meson setup build && ninja -C build`
Expected: FAIL (compile error: `fft.hpp` has not been created yet).

- [ ] **Step 4: Implement** `src/fft.hpp` and `src/fft.cpp`

`src/fft.hpp`:
```cpp
#pragma once
#include <complex>
#include <cstddef>
#include <vector>

namespace dtln {

using cf = std::complex<float>;

// Iterative radix-2 FFT. Size must be a power of two >= 2.
class Fft {
 public:
  explicit Fft(size_t n);
  size_t size() const { return n_; }
  void forward(cf* data) const;  // in place, unscaled
  void inverse(cf* data) const;  // in place, scaled by 1/n
  void rfft(const float* in, cf* out);    // n reals -> n/2+1 bins
  void irfft(const cf* in, float* out);   // n/2+1 bins -> n reals

 private:
  void transform(cf* data, bool inverse) const;
  size_t n_;
  std::vector<size_t> rev_;
  std::vector<cf> tw_;  // exp(-2*pi*i*k/n), k < n/2
  std::vector<cf> scratch_;
};

}  // namespace dtln
```

`src/fft.cpp`:
```cpp
#include "fft.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace dtln {

Fft::Fft(size_t n) : n_(n), rev_(n), tw_(n / 2), scratch_(n) {
  if (n < 2 || (n & (n - 1))) throw std::invalid_argument("Fft size must be a power of two >= 2");
  size_t bits = 0;
  while ((size_t(1) << bits) < n) ++bits;
  for (size_t i = 0; i < n; ++i) {
    size_t r = 0;
    for (size_t b = 0; b < bits; ++b)
      if (i & (size_t(1) << b)) r |= size_t(1) << (bits - 1 - b);
    rev_[i] = r;
  }
  for (size_t k = 0; k < n / 2; ++k) {
    double a = -2.0 * M_PI * double(k) / double(n);
    tw_[k] = cf(float(std::cos(a)), float(std::sin(a)));
  }
}

void Fft::transform(cf* d, bool inv) const {
  for (size_t i = 0; i < n_; ++i)
    if (i < rev_[i]) std::swap(d[i], d[rev_[i]]);
  for (size_t len = 2; len <= n_; len <<= 1) {
    const size_t half = len / 2, step = n_ / len;
    for (size_t i = 0; i < n_; i += len) {
      for (size_t j = 0; j < half; ++j) {
        cf w = tw_[j * step];
        if (inv) w = std::conj(w);
        const cf u = d[i + j], v = d[i + j + half] * w;
        d[i + j] = u + v;
        d[i + j + half] = u - v;
      }
    }
  }
  if (inv) {
    const float s = 1.0f / float(n_);
    for (size_t i = 0; i < n_; ++i) d[i] *= s;
  }
}

void Fft::forward(cf* d) const { transform(d, false); }
void Fft::inverse(cf* d) const { transform(d, true); }

void Fft::rfft(const float* in, cf* out) {
  for (size_t i = 0; i < n_; ++i) scratch_[i] = cf(in[i], 0.f);
  forward(scratch_.data());
  for (size_t k = 0; k <= n_ / 2; ++k) out[k] = scratch_[k];
}

void Fft::irfft(const cf* in, float* out) {
  for (size_t k = 0; k <= n_ / 2; ++k) scratch_[k] = in[k];
  for (size_t k = 1; k < n_ / 2; ++k) scratch_[n_ - k] = std::conj(in[k]);
  // As numpy.fft.irfft does: the imaginary parts of DC and Nyquist are ignored.
  scratch_[0] = cf(scratch_[0].real(), 0.f);
  scratch_[n_ / 2] = cf(scratch_[n_ / 2].real(), 0.f);
  inverse(scratch_.data());
  for (size_t i = 0; i < n_; ++i) out[i] = scratch_[i].real();
}

}  // namespace dtln
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `ninja -C build && meson test -C build --print-errorlogs`
Expected: PASS (`fft` OK).

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "Scaffold meson project and add FFT

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
```

---

### Task 2: SPA shim skeleton and alignment probe

This task builds a passthrough plugin that PipeWire can load, plus a debug "probe" that dumps what the module passes to `run()`. It answers the spec's open question: does `module-echo-cancel` already align the reference with the mic? The probe code is removed in Task 8.

**Files:**
- Create: `src/aec_plugin.cpp`, `tools/measure_lag.py`, `docs/alignment.md`
- Modify: `meson.build`

**Interfaces:**
- Consumes: nothing from earlier tasks except the build scaffold.
- Produces: the SPA factory `spa.aec.dtln` in `libspa-aec-dtln.so` (passthrough for now). Probe config key `dtln.probe_dir` (debug only; writes `rec.f32`, `play.f32` as mono float32 at the graph rate, and `info.txt`, for the first 20 s).

- [ ] **Step 1: Write the shim** `src/aec_plugin.cpp`

```cpp
// Passthrough SPA AEC plugin with a debug probe. Replaced by the real shim in Task 8.
#include <spa/interfaces/audio/aec.h>
#include <spa/param/audio/raw.h>
#include <spa/support/log.h>
#include <spa/support/plugin.h>
#include <spa/utils/defs.h>
#include <spa/utils/dict.h>
#include <spa/utils/hook.h>
#include <spa/utils/names.h>
#include <spa/utils/string.h>

#include <cerrno>
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace {

struct State {
  std::string probe_dir;
  FILE* probe_rec = nullptr;
  FILE* probe_play = nullptr;
  uint32_t rate = 48000, rec_ch = 1, play_ch = 1, out_ch = 1;
  uint64_t probed = 0;
  std::vector<float> mono_rec, mono_play;
};

struct Impl {
  struct spa_handle handle;
  struct spa_audio_aec aec;
  struct spa_log* log;
  struct spa_hook_list hooks;
  State* st;
};

int impl_add_listener(void* object, struct spa_hook* listener,
                      const struct spa_audio_aec_events* events, void* data) {
  auto* self = static_cast<Impl*>(object);
  spa_hook_list_append(&self->hooks, listener, events, data);
  return 0;
}

int impl_init2(void* object, const struct spa_dict* args, struct spa_audio_info_raw* play,
               struct spa_audio_info_raw* rec, struct spa_audio_info_raw* out) {
  auto* self = static_cast<Impl*>(object);
  State& st = *self->st;
  if (args) {
    const struct spa_dict_item* it;
    spa_dict_for_each(it, args) {
      if (spa_streq(it->key, "dtln.probe_dir")) st.probe_dir = it->value;
    }
  }
  st.rate = rec->rate ? rec->rate : 48000;
  st.rec_ch = rec->channels ? rec->channels : 1;
  st.play_ch = play->channels ? play->channels : 1;
  st.out_ch = out->channels ? out->channels : st.rec_ch;
  st.mono_rec.assign(4096, 0.f);
  st.mono_play.assign(4096, 0.f);
  if (!st.probe_dir.empty()) {
    st.probe_rec = std::fopen((st.probe_dir + "/rec.f32").c_str(), "wb");
    st.probe_play = std::fopen((st.probe_dir + "/play.f32").c_str(), "wb");
    if (FILE* f = std::fopen((st.probe_dir + "/info.txt").c_str(), "w")) {
      std::fprintf(f, "rate=%u rec_ch=%u play_ch=%u out_ch=%u\n", st.rate, st.rec_ch, st.play_ch,
                   st.out_ch);
      std::fclose(f);
    }
  }
  spa_log_info(self->log, "spa-aec-dtln: init rate=%u rec=%u play=%u out=%u", st.rate, st.rec_ch,
               st.play_ch, st.out_ch);
  return 0;
}

int impl_init(void* object, const struct spa_dict* args, const struct spa_audio_info_raw* info) {
  struct spa_audio_info_raw a = *info, b = *info, c = *info;
  return impl_init2(object, args, &a, &b, &c);
}

int impl_run(void* object, const float* rec[], const float* play[], float* out[], uint32_t n) {
  auto* self = static_cast<Impl*>(object);
  State& st = *self->st;
  if (st.probe_rec && st.probed < uint64_t(st.rate) * 20) {
    for (uint32_t off = 0; off < n; off += 4096) {
      const uint32_t m = std::min<uint32_t>(4096, n - off);
      for (uint32_t i = 0; i < m; ++i) {
        float r = 0.f, p = 0.f;
        for (uint32_t c = 0; c < st.rec_ch; ++c) r += rec[c][off + i];
        for (uint32_t c = 0; c < st.play_ch; ++c) p += play[c][off + i];
        st.mono_rec[i] = r / float(st.rec_ch);
        st.mono_play[i] = p / float(st.play_ch);
      }
      std::fwrite(st.mono_rec.data(), sizeof(float), m, st.probe_rec);
      std::fwrite(st.mono_play.data(), sizeof(float), m, st.probe_play);
    }
    st.probed += n;
  }
  for (uint32_t c = 0; c < st.out_ch; ++c)
    std::memcpy(out[c], rec[c < st.rec_ch ? c : 0], n * sizeof(float));
  return 0;
}

int impl_set_props(void*, const struct spa_dict*) { return 0; }
int impl_activate(void*) { return 0; }
int impl_deactivate(void*) { return 0; }

const struct spa_audio_aec_methods impl_aec = {
    SPA_VERSION_AUDIO_AEC_METHODS,
    impl_add_listener,
    impl_init,
    impl_run,
    impl_set_props,
    impl_activate,
    impl_deactivate,
    nullptr,  // enum_props
    nullptr,  // get_params
    nullptr,  // set_params
    impl_init2,
};

int impl_get_interface(struct spa_handle* handle, const char* type, void** interface) {
  auto* self = reinterpret_cast<Impl*>(handle);
  if (spa_streq(type, SPA_TYPE_INTERFACE_AUDIO_AEC)) {
    *interface = &self->aec;
    return 0;
  }
  return -ENOENT;
}

int impl_clear(struct spa_handle* handle) {
  auto* self = reinterpret_cast<Impl*>(handle);
  if (self->st) {
    if (self->st->probe_rec) std::fclose(self->st->probe_rec);
    if (self->st->probe_play) std::fclose(self->st->probe_play);
    delete self->st;
    self->st = nullptr;
  }
  return 0;
}

size_t impl_get_size(const struct spa_handle_factory*, const struct spa_dict*) {
  return sizeof(Impl);
}

int impl_init_handle(const struct spa_handle_factory*, struct spa_handle* handle,
                     const struct spa_dict*, const struct spa_support* support,
                     uint32_t n_support) {
  auto* self = reinterpret_cast<Impl*>(handle);
  self->handle.version = SPA_VERSION_HANDLE;
  self->handle.get_interface = impl_get_interface;
  self->handle.clear = impl_clear;
  self->log = static_cast<struct spa_log*>(spa_support_find(support, n_support, SPA_TYPE_INTERFACE_Log));
  spa_hook_list_init(&self->hooks);
  self->aec.iface = SPA_INTERFACE_INIT(SPA_TYPE_INTERFACE_AUDIO_AEC, SPA_VERSION_AUDIO_AEC,
                                       &impl_aec, self);
  self->aec.name = "dtln";
  self->aec.info = nullptr;
  self->aec.latency = "1024/48000";
  self->st = new (std::nothrow) State();
  return self->st ? 0 : -ENOMEM;
}

const struct spa_interface_info impl_interfaces[] = {
    {SPA_TYPE_INTERFACE_AUDIO_AEC},
};

int impl_enum_interface_info(const struct spa_handle_factory*, const struct spa_interface_info** info,
                             uint32_t* index) {
  if (*index >= SPA_N_ELEMENTS(impl_interfaces)) return 0;
  *info = &impl_interfaces[(*index)++];
  return 1;
}

const struct spa_handle_factory impl_factory = {
    SPA_VERSION_HANDLE_FACTORY, "spa.aec.dtln", nullptr, impl_get_size,
    impl_init_handle,           impl_enum_interface_info,
};

}  // namespace

extern "C" SPA_EXPORT int spa_handle_factory_enum(const struct spa_handle_factory** factory,
                                                  uint32_t* index) {
  if (*index != 0) return 0;
  *factory = &impl_factory;
  (*index)++;
  return 1;
}
```

- [ ] **Step 2: Add the plugin target to `meson.build`** (append)

```meson
spa = dependency('libspa-0.2', required: get_option('plugin'))
if spa.found()
  spa_plugindir = spa.get_variable(pkgconfig: 'plugindir',
    default_value: get_option('prefix') / get_option('libdir') / 'spa-0.2')
  shared_module('spa-aec-dtln', 'src/aec_plugin.cpp',
    name_prefix: 'lib',
    dependencies: [core_dep, spa],
    gnu_symbol_visibility: 'hidden',
    install: true,
    install_dir: spa_plugindir / 'aec')
endif
```

- [ ] **Step 3: Build and check the exported factory**

Run: `ninja -C build && nm -D build/libspa-aec-dtln.so | grep spa_handle_factory_enum && strings build/libspa-aec-dtln.so | grep spa.aec`
Expected: `spa_handle_factory_enum` is listed as `T`, and `spa.aec.dtln` appears.

- [ ] **Step 4: Write the lag measurement tool** `tools/measure_lag.py`

```python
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
```

- [ ] **Step 5: Install and run the probe** (needs root; the human runs the `sudo` line)

Run in the repo:
```bash
! sudo meson install -C build
```
Then, with the repo's `echo-cancel` side module (this does not touch your live config):
```bash
mkdir -p /tmp/dtln-probe
ID=$(pw-cli load-module libpipewire-module-echo-cancel '{ library.name = aec/libspa-aec-dtln aec.args = { dtln.probe_dir = /tmp/dtln-probe } capture.props = { node.name = "dtln-probe-capture" } source.props = { node.name = "dtln-probe-source" } sink.props = { node.name = "dtln-probe-sink" } playback.props = { node.name = "dtln-probe-playback" } }' | grep -o 'id: [0-9]*' | head -1 | cut -d' ' -f2)
echo "module id: $ID"
# play speech through the probe sink (it goes to the real speakers) and let the mic hear it
espeak-ng -v en-us -w /tmp/dtln-probe-say.wav "This is a test of the echo path. One two three four five six seven eight nine ten. The quick brown fox jumps over the lazy dog." 
paplay --device=dtln-probe-sink /tmp/dtln-probe-say.wav
sleep 2
pw-cli unload-module "$ID"
python3 tools/measure_lag.py /tmp/dtln-probe
```
Expected: the module loads (a `dtln-probe-source` node appears in `pw-cli ls Node`), `/tmp/dtln-probe/rec.f32` and `play.f32` exist, and the script prints a lag with a clear peak (peak much larger than the median). If PipeWire logs `aec plugin ... not available`, check `journalctl --user -u pipewire -n 30` and compare the factory name with `strings /usr/lib/spa-0.2/aec/libspa-aec-null.so | grep spa.aec`; the pattern must be `spa.aec.<name>`.

- [ ] **Step 6: Record the result in `docs/alignment.md`**

Write the measured lag, the speaker setup, and the conclusion in this form (replace the bracketed items with the measured values):

```markdown
# Alignment probe

Date: 2026-12-07. Setup: <speaker/mic, graph rate>.

Measured lag between the reference (`play`) and the echo in the mic (`rec`) as passed
to the plugin by `module-echo-cancel`: <N> ms (<M> samples at <rate> Hz).

Conclusion: <the module does / does not pre-align the reference>. The delay tracker
(Task 4) is <a safety net / required>. Maximum lag to support: <value> ms.
```

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "Add passthrough SPA plugin with alignment probe

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
```

---

### Task 3: Resampler

**Files:**
- Create: `src/resampler.hpp`, `src/resampler.cpp`, `tests/test_resampler.cpp`
- Modify: `meson.build` (add `'src/resampler.cpp'` to `core_sources`), `tests/meson.build` (add `'resampler'` to `unit_tests`)

**Interfaces:**
- Produces: `class dtln::Resampler { Resampler(unsigned in_rate, unsigned out_rate); void process(const float* in, size_t n_in, std::vector<float>& out); double latency_seconds() const; }`. `process` clears `out`, then appends every output sample that has become available. Output is chunk-invariant: feeding the same stream in any chunking gives the identical sample sequence. Hot-path allocation: `out` and the internal history are reserved at construction for blocks up to 65536 input samples; larger blocks may allocate.
- Throws `std::invalid_argument` for a zero rate.

- [ ] **Step 1: Write the failing tests** `tests/test_resampler.cpp`

```cpp
#include <cmath>
#include <vector>

#include "check.hpp"
#include "resampler.hpp"

static std::vector<float> tone(double f, double fs, size_t n, double amp = 0.5) {
  std::vector<float> x(n);
  for (size_t i = 0; i < n; ++i) x[i] = float(amp * std::sin(2.0 * M_PI * f * double(i) / fs));
  return x;
}
static double rms(const std::vector<float>& x, size_t a, size_t b) {
  double s = 0;
  for (size_t i = a; i < b; ++i) s += double(x[i]) * x[i];
  return std::sqrt(s / double(b - a));
}

int main() {
  // 1. 48k -> 16k keeps a 1 kHz tone at the right amplitude.
  {
    dtln::Resampler r(48000, 16000);
    auto x = tone(1000, 48000, 48000);
    std::vector<float> y;
    r.process(x.data(), x.size(), y);
    CHECK(y.size() >= 15990 && y.size() <= 16010);
    CHECK_NEAR(rms(y, 1000, y.size() - 100), 0.5 / std::sqrt(2.0), 0.005);
  }
  // 2. A tone above the new Nyquist (10 kHz at 16 kHz output) is strongly attenuated.
  {
    dtln::Resampler r(48000, 16000);
    auto x = tone(10000, 48000, 48000);
    std::vector<float> y;
    r.process(x.data(), x.size(), y);
    CHECK(rms(y, 1000, y.size() - 100) < 0.5 / std::sqrt(2.0) * 0.01);  // below -40 dB
  }
  // 3. Round trip 48k -> 16k -> 48k keeps a 2 kHz tone.
  {
    dtln::Resampler down(48000, 16000), up(16000, 48000);
    auto x = tone(2000, 48000, 96000);
    std::vector<float> a, b;
    down.process(x.data(), x.size(), a);
    up.process(a.data(), a.size(), b);
    CHECK(b.size() > 90000);
    CHECK_NEAR(rms(b, 4000, b.size() - 4000), 0.5 / std::sqrt(2.0), 0.01);
  }
  // 4. 44.1k -> 16k (rational 160/441) produces the right number of samples.
  {
    dtln::Resampler r(44100, 16000);
    auto x = tone(1000, 44100, 44100);
    std::vector<float> y;
    r.process(x.data(), x.size(), y);
    CHECK(y.size() >= 15980 && y.size() <= 16020);
    CHECK_NEAR(rms(y, 1000, y.size() - 100), 0.5 / std::sqrt(2.0), 0.005);
  }
  // 5. Chunk invariance: odd chunk sizes give exactly the same output as one big call.
  {
    auto x = tone(1500, 48000, 20000);
    dtln::Resampler whole(48000, 16000), parts(48000, 16000);
    std::vector<float> want, got, tmp;
    whole.process(x.data(), x.size(), want);
    size_t pos = 0, chunk = 1;
    while (pos < x.size()) {
      size_t n = std::min(chunk, x.size() - pos);
      parts.process(x.data() + pos, n, tmp);
      got.insert(got.end(), tmp.begin(), tmp.end());
      pos += n;
      chunk = chunk * 3 % 997 + 1;
    }
    CHECK(got.size() == want.size());
    for (size_t i = 0; i < got.size(); ++i) CHECK(got[i] == want[i]);
  }
  return 0;
}
```

- [ ] **Step 2: Run to verify failure**

Run: `ninja -C build`
Expected: FAIL (compile error: `resampler.hpp` missing).

- [ ] **Step 3: Implement** `src/resampler.hpp`

```cpp
#pragma once
#include <cstddef>
#include <vector>

namespace dtln {

// Streaming rational polyphase resampler: Kaiser-windowed sinc (beta 9, ~90 dB stopband).
class Resampler {
 public:
  Resampler(unsigned in_rate, unsigned out_rate);
  // Appends n_in input samples and writes every newly available output sample to `out`
  // (cleared first).
  void process(const float* in, size_t n_in, std::vector<float>& out);
  double latency_seconds() const;

 private:
  unsigned L_, M_, in_rate_;
  std::vector<float> h_;     // taps at the upsampled rate, gain L
  std::vector<float> hist_;  // input history
  long long base_ = 0;       // absolute input index of hist_[0]
  long long total_in_ = 0;   // inputs received
  long long next_m_ = 0;     // next output index
};

}  // namespace dtln
```

- [ ] **Step 4: Implement** `src/resampler.cpp`

```cpp
#include "resampler.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace dtln {
namespace {

double bessel_i0(double x) {
  double sum = 1.0, term = 1.0;
  for (int k = 1; k < 60; ++k) {
    term *= (x / (2.0 * k)) * (x / (2.0 * k));
    sum += term;
    if (term < 1e-14 * sum) break;
  }
  return sum;
}

}  // namespace

Resampler::Resampler(unsigned in_rate, unsigned out_rate) : in_rate_(in_rate) {
  if (in_rate == 0 || out_rate == 0) throw std::invalid_argument("sample rate must be > 0");
  const unsigned g = std::gcd(in_rate, out_rate);
  L_ = out_rate / g;
  M_ = in_rate / g;
  const unsigned mx = std::max(L_, M_);
  const size_t N = size_t(2) * 16 * mx + 1;  // 16 zero crossings each side
  const double fc = 0.5 / double(mx) * 0.94;  // cycles/sample at the upsampled rate
  const double beta = 9.0, c = double(N - 1) / 2.0, i0b = bessel_i0(beta);
  h_.resize(N);
  for (size_t j = 0; j < N; ++j) {
    const double t = double(j) - c;
    const double x = 2.0 * fc * t;
    const double sinc = (std::fabs(x) < 1e-12) ? 1.0 : std::sin(M_PI * x) / (M_PI * x);
    const double r = t / c;
    const double w = bessel_i0(beta * std::sqrt(std::max(0.0, 1.0 - r * r))) / i0b;
    h_[j] = float(double(L_) * 2.0 * fc * sinc * w);
  }
  hist_.reserve(N + (size_t(1) << 16));
}

double Resampler::latency_seconds() const {
  return double(h_.size() - 1) / 2.0 / (double(L_) * double(in_rate_));
}

void Resampler::process(const float* in, size_t n_in, std::vector<float>& out) {
  out.clear();
  if (out.capacity() < (size_t(1) << 16)) out.reserve(size_t(1) << 16);
  hist_.insert(hist_.end(), in, in + n_in);
  total_in_ += static_cast<long long>(n_in);
  const long long N = static_cast<long long>(h_.size());
  auto kmin_for = [&](long long u) -> long long {
    return (u - (N - 1) <= 0) ? 0 : (u - (N - 1) + L_ - 1) / L_;
  };
  for (;;) {
    const long long u = next_m_ * M_;
    const long long kmax = u / L_;
    if (kmax >= total_in_) break;
    double acc = 0.0;
    for (long long k = kmin_for(u); k <= kmax; ++k)
      acc += double(h_[size_t(u - k * L_)]) * double(hist_[size_t(k - base_)]);
    out.push_back(float(acc));
    ++next_m_;
  }
  const long long keep_from = kmin_for(next_m_ * M_);
  if (keep_from > base_) {
    hist_.erase(hist_.begin(), hist_.begin() + (keep_from - base_));
    base_ = keep_from;
  }
}

}  // namespace dtln
```

- [ ] **Step 5: Register the new files**

In `meson.build` change `core_sources` to:
```meson
core_sources = files(
  'src/fft.cpp',
  'src/resampler.cpp',
)
```
In `tests/meson.build` change the first line to `unit_tests = ['fft', 'resampler']`.

- [ ] **Step 6: Run the tests**

Run: `ninja -C build && meson test -C build --print-errorlogs`
Expected: PASS (`fft`, `resampler`).

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "Add streaming polyphase resampler

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
```

---

### Task 4: Delay estimator, tracker and reference delay line

**Files:**
- Create: `src/delay.hpp`, `src/delay.cpp`, `src/fifo.hpp`, `tests/test_delay.cpp`
- Modify: `meson.build` (add `'src/delay.cpp'`), `tests/meson.build` (add `'delay'`)

**Interfaces:**
- Consumes: `dtln::Fft`, `dtln::cf` from Task 1.
- Produces:
  - `struct dtln::DelayResult { int lag = 0; float confidence = 0.f; }`
  - `class dtln::GccPhat { explicit GccPhat(size_t n); DelayResult run(const float* mic, const float* ref, int max_lag); }`: `n` is a power of two; returns the lag in samples at which the mic echo trails the reference (`mic[t] ~ ref[t - lag]`), searched in `[0, max_lag]`; `confidence` is peak over the mean absolute correlation in the search range.
  - `class dtln::RefDelay { explicit RefDelay(size_t max_lag); void process(const float* in, float* out, size_t n, size_t lag); }`: `out[t] = in[t - lag]`, lag clamped to `max_lag`.
  - `class dtln::DelayTracker { DelayTracker(int max_lag, size_t window = 8192, size_t hop = 16000, float min_conf = 4.f); void push(const float* mic, const float* ref, size_t n); int lag() const; bool locked() const; }`: re-estimates every `hop` samples on the last `window` samples; accepts a lag only after two consecutive confident estimates within 2 samples of each other; otherwise keeps the last accepted lag.
  - `class dtln::Fifo { explicit Fifo(size_t capacity); size_t size() const; void push(const float*, size_t); const float* data() const; void pop(size_t n); }`: on overflow the oldest samples are dropped (never throws, never reallocates after construction).

- [ ] **Step 1: Write the failing tests** `tests/test_delay.cpp`

```cpp
#include <cmath>
#include <random>
#include <vector>

#include "check.hpp"
#include "delay.hpp"
#include "fifo.hpp"

static std::vector<float> noise(size_t n, unsigned seed, float amp = 0.3f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d(0.f, amp);
  std::vector<float> x(n);
  for (auto& v : x) v = d(rng);
  return x;
}
static std::vector<float> delayed(const std::vector<float>& x, size_t lag) {
  std::vector<float> y(x.size(), 0.f);
  for (size_t i = lag; i < x.size(); ++i) y[i] = x[i - lag];
  return y;
}

int main() {
  // 1. GCC-PHAT finds a known delay in noisy data.
  {
    const size_t n = 8192;
    auto ref = noise(n, 1);
    auto mic = delayed(ref, 1234);
    auto extra = noise(n, 2, 0.1f);
    for (size_t i = 0; i < n; ++i) mic[i] = 0.5f * mic[i] + extra[i];
    dtln::GccPhat g(n);
    auto r = g.run(mic.data(), ref.data(), 3200);
    CHECK(r.lag == 1234);
    CHECK(r.confidence > 8.f);
  }
  // 2. Unrelated signals give low confidence.
  {
    const size_t n = 8192;
    auto a = noise(n, 3), b = noise(n, 4);
    dtln::GccPhat g(n);
    CHECK(g.run(a.data(), b.data(), 3200).confidence < 6.f);
  }
  // 3. RefDelay delays an impulse by exactly `lag` samples and clamps to max_lag.
  {
    dtln::RefDelay d(100);
    std::vector<float> in(300, 0.f), out(300, 0.f);
    in[10] = 1.f;
    d.process(in.data(), out.data(), 300, 40);
    CHECK(out[50] == 1.f);
    for (size_t i = 0; i < 300; ++i)
      if (i != 50) CHECK(out[i] == 0.f);
    dtln::RefDelay c(100);
    std::vector<float> out2(300, 0.f);
    c.process(in.data(), out2.data(), 300, 5000);  // clamped to 100
    CHECK(out2[110] == 1.f);
  }
  // 4. The tracker locks onto the delay, in odd-sized pushes, and ignores silence afterwards.
  {
    const size_t n = 16000 * 6;
    auto ref = noise(n, 5);
    auto mic = delayed(ref, 800);
    dtln::DelayTracker t(3200);
    CHECK(!t.locked());
    size_t pos = 0, chunk = 128;
    while (pos < n) {
      size_t m = std::min(chunk, n - pos);
      t.push(mic.data() + pos, ref.data() + pos, m);
      pos += m;
      chunk = chunk % 700 + 97;
    }
    CHECK(t.locked());
    CHECK(std::abs(t.lag() - 800) <= 1);
    std::vector<float> zeros(16000 * 3, 0.f);
    t.push(zeros.data(), zeros.data(), zeros.size());
    CHECK(std::abs(t.lag() - 800) <= 1);  // silence does not move the estimate
  }
  // 5. Fifo: push/pop/overflow drops the oldest samples.
  {
    dtln::Fifo f(8);
    float a[6] = {1, 2, 3, 4, 5, 6};
    f.push(a, 6);
    CHECK(f.size() == 6 && f.data()[0] == 1.f);
    f.pop(2);
    CHECK(f.size() == 4 && f.data()[0] == 3.f);
    float b[6] = {7, 8, 9, 10, 11, 12};
    f.push(b, 6);  // 10 samples into capacity 8: oldest two dropped
    CHECK(f.size() == 8 && f.data()[0] == 5.f && f.data()[7] == 12.f);
  }
  return 0;
}
```

- [ ] **Step 2: Run to verify failure**

Run: `ninja -C build`
Expected: FAIL (compile error: `delay.hpp`, `fifo.hpp` missing).

- [ ] **Step 3: Implement** `src/fifo.hpp`

```cpp
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

namespace dtln {

// Fixed-capacity FIFO of floats. Never allocates after construction; on overflow the
// oldest samples are dropped.
class Fifo {
 public:
  explicit Fifo(size_t capacity) : buf_(capacity) {}
  size_t size() const { return tail_ - head_; }
  const float* data() const { return buf_.data() + head_; }
  void push(const float* p, size_t n) {
    if (n >= buf_.size()) {  // keep only the newest `capacity` samples
      std::memcpy(buf_.data(), p + (n - buf_.size()), buf_.size() * sizeof(float));
      head_ = 0;
      tail_ = buf_.size();
      return;
    }
    if (tail_ + n > buf_.size()) {
      std::memmove(buf_.data(), buf_.data() + head_, size() * sizeof(float));
      tail_ -= head_;
      head_ = 0;
    }
    if (tail_ + n > buf_.size()) {  // still full: drop oldest
      const size_t drop = tail_ + n - buf_.size();
      std::memmove(buf_.data(), buf_.data() + drop, (tail_ - drop) * sizeof(float));
      tail_ -= drop;
    }
    std::memcpy(buf_.data() + tail_, p, n * sizeof(float));
    tail_ += n;
  }
  void pop(size_t n) {
    head_ += std::min(n, size());
    if (head_ == tail_) head_ = tail_ = 0;
  }

 private:
  std::vector<float> buf_;
  size_t head_ = 0, tail_ = 0;
};

}  // namespace dtln
```

- [ ] **Step 4: Implement** `src/delay.hpp`

```cpp
#pragma once
#include <cstddef>
#include <vector>

#include "fft.hpp"

namespace dtln {

struct DelayResult {
  int lag = 0;            // samples; mic[t] ~ ref[t - lag]
  float confidence = 0.f; // peak / mean |correlation| in the search range
};

// GCC-PHAT delay estimation on two equally long windows of n samples (n power of two).
class GccPhat {
 public:
  explicit GccPhat(size_t n);
  DelayResult run(const float* mic, const float* ref, int max_lag);

 private:
  Fft fft_;
  std::vector<cf> x_, y_;
};

// out[t] = in[t - lag], lag clamped to max_lag.
class RefDelay {
 public:
  explicit RefDelay(size_t max_lag);
  void process(const float* in, float* out, size_t n, size_t lag);

 private:
  std::vector<float> ring_;
  size_t pos_ = 0;
};

// Rolling delay tracker. Re-estimates every `hop` samples on the last `window` samples.
class DelayTracker {
 public:
  DelayTracker(int max_lag, size_t window = 8192, size_t hop = 16000, float min_conf = 4.f);
  void push(const float* mic, const float* ref, size_t n);
  int lag() const { return lag_; }
  bool locked() const { return locked_; }

 private:
  void estimate();
  int max_lag_;
  size_t window_, hop_;
  float min_conf_;
  GccPhat gcc_;
  std::vector<float> mic_, ref_, m_, r_, hann_;
  size_t pos_ = 0, filled_ = 0, since_ = 0;
  int lag_ = 0, candidate_ = 0, agree_ = 0;
  bool locked_ = false;
};

}  // namespace dtln
```

- [ ] **Step 5: Implement** `src/delay.cpp`

```cpp
#include "delay.hpp"

#include <algorithm>
#include <cmath>

namespace dtln {

GccPhat::GccPhat(size_t n) : fft_(n), x_(n), y_(n) {}

DelayResult GccPhat::run(const float* mic, const float* ref, int max_lag) {
  const size_t n = fft_.size();
  for (size_t i = 0; i < n; ++i) {
    x_[i] = cf(mic[i], 0.f);
    y_[i] = cf(ref[i], 0.f);
  }
  fft_.forward(x_.data());
  fft_.forward(y_.data());
  for (size_t k = 0; k < n; ++k) {
    const cf c = x_[k] * std::conj(y_[k]);
    const float m = std::abs(c);
    x_[k] = m > 1e-12f ? c / m : cf(0.f, 0.f);
  }
  fft_.inverse(x_.data());
  const int hi = std::min<int>(max_lag, int(n) - 1);
  int best = 0;
  float peak = -1.f, sum = 0.f;
  for (int t = 0; t <= hi; ++t) {
    const float v = std::abs(x_[size_t(t)].real());
    sum += v;
    if (v > peak) {
      peak = v;
      best = t;
    }
  }
  DelayResult r;
  r.lag = best;
  r.confidence = peak / (sum / float(hi + 1) + 1e-12f);
  return r;
}

RefDelay::RefDelay(size_t max_lag) : ring_(max_lag + 1, 0.f) {}

void RefDelay::process(const float* in, float* out, size_t n, size_t lag) {
  const size_t sz = ring_.size();
  lag = std::min(lag, sz - 1);
  for (size_t i = 0; i < n; ++i) {
    ring_[pos_] = in[i];
    out[i] = ring_[(pos_ + sz - lag) % sz];
    pos_ = (pos_ + 1) % sz;
  }
}

DelayTracker::DelayTracker(int max_lag, size_t window, size_t hop, float min_conf)
    : max_lag_(max_lag), window_(window), hop_(hop), min_conf_(min_conf), gcc_(window),
      mic_(window, 0.f), ref_(window, 0.f), m_(window), r_(window), hann_(window) {
  for (size_t i = 0; i < window; ++i)
    hann_[i] = 0.5f - 0.5f * float(std::cos(2.0 * M_PI * double(i) / double(window - 1)));
}

void DelayTracker::push(const float* mic, const float* ref, size_t n) {
  for (size_t i = 0; i < n; ++i) {
    mic_[pos_] = mic[i];
    ref_[pos_] = ref[i];
    pos_ = (pos_ + 1) % window_;
    if (filled_ < window_) ++filled_;
    ++since_;
  }
  if (filled_ >= window_ && since_ >= hop_) {
    since_ = 0;
    estimate();
  }
}

void DelayTracker::estimate() {
  double em = 0.0, er = 0.0;
  for (size_t i = 0; i < window_; ++i) {
    const size_t idx = (pos_ + i) % window_;
    m_[i] = mic_[idx] * hann_[i];
    r_[i] = ref_[idx] * hann_[i];
    em += double(m_[i]) * m_[i];
    er += double(r_[i]) * r_[i];
  }
  const double floor_e = 1e-7 * double(window_);  // about -70 dBFS RMS: too quiet to measure
  if (em < floor_e || er < floor_e) return;
  const DelayResult res = gcc_.run(m_.data(), r_.data(), max_lag_);
  if (res.confidence < min_conf_) return;
  if (std::abs(res.lag - candidate_) <= 2 && agree_ > 0) {
    ++agree_;
  } else {
    candidate_ = res.lag;
    agree_ = 1;
  }
  if (agree_ >= 2) {
    lag_ = candidate_;
    locked_ = true;
  }
}

}  // namespace dtln
```

- [ ] **Step 6: Register the new files**

`meson.build` `core_sources` becomes `files('src/fft.cpp', 'src/resampler.cpp', 'src/delay.cpp')`.
`tests/meson.build` first line becomes `unit_tests = ['fft', 'resampler', 'delay']`.

- [ ] **Step 7: Run the tests**

Run: `ninja -C build && meson test -C build --print-errorlogs`
Expected: PASS (`fft`, `resampler`, `delay`).

- [ ] **Step 8: Commit**

```bash
git add -A
git commit -m "Add GCC-PHAT delay tracker, reference delay line and FIFO

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
```

---

### Task 5: Model conversion and golden-vector tools

These Python tools run in an isolated Python 3.12 environment (TensorFlow is only needed here, never at runtime). They reproduce exactly what the spike did.

**Files:**
- Create: `tools/requirements-convert.txt`, `tools/convert_models.py`, `tools/make_golden.py`

**Interfaces:**
- Produces: `models/dtln_aec_<size>_{1,2}.onnx` (sizes 128, 256, 512) and the upstream TFLite files in `models/tflite/`; golden vectors `golden/mic.f32`, `golden/ref.f32`, `golden/out.f32` (raw little-endian float32, mono, 16 kHz, length a multiple of 128; `out.f32` is the TFLite model's hop-by-hop output with no padding and zero initial states).

- [ ] **Step 1: Write** `tools/requirements-convert.txt`

```
tensorflow-cpu==2.16.2
tf2onnx==1.16.1
onnx
onnxruntime
numpy<2
scipy
```

- [ ] **Step 2: Write** `tools/convert_models.py`

```python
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
```

- [ ] **Step 3: Write** `tools/make_golden.py`

```python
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
```

- [ ] **Step 4: Run both tools in an isolated environment**

```bash
uv venv --python 3.12 .venv-convert
uv pip install --python .venv-convert/bin/python -r tools/requirements-convert.txt
.venv-convert/bin/python tools/convert_models.py
.venv-convert/bin/python tools/make_golden.py
ls -la models golden
```
Expected: `models/dtln_aec_{128,256,512}_{1,2}.onnx` exist (the 512 files are about 17 MB and 23 MB), `models/tflite/` holds the six upstream files, and `golden/` has `mic.f32`, `ref.f32`, `out.f32` of 640000 bytes each (160000 samples). All of `models/`, `golden/` and `.venv-convert/` are git-ignored.

- [ ] **Step 5: Commit**

```bash
git add tools
git commit -m "Add model conversion and golden-vector tools

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
```

---

### Task 6: DTLN engine and golden test

**Files:**
- Create: `src/hop_processor.hpp`, `src/dtln_engine.hpp`, `src/dtln_engine.cpp`, `tests/test_engine.cpp`
- Modify: `meson.build`, `tests/meson.build`

**Interfaces:**
- Consumes: `dtln::Fft`/`cf` (Task 1).
- Produces:
  - `class dtln::HopProcessor { virtual ~HopProcessor() = default; virtual void process_hop(const float* mic, const float* ref, float* out) = 0; static constexpr size_t kHop = 128; }`: processes exactly 128 mono samples at 16 kHz.
  - `class dtln::DtlnEngine : public HopProcessor`, constructed with `DtlnEngine::Config { std::string model_dir = "/usr/share/spa-aec-dtln/models"; int model_size = 512; int threads = 1; }`. Throws `std::runtime_error` (message names the missing file and directory) if a model cannot be loaded or has an unexpected structure. Output lags input by 384 samples (24 ms).

- [ ] **Step 1: Write the abstract interface** `src/hop_processor.hpp`

```cpp
#pragma once
#include <cstddef>

namespace dtln {

// Processes exactly kHop mono samples at 16 kHz: microphone + loudspeaker reference in,
// cleaned microphone out.
class HopProcessor {
 public:
  static constexpr size_t kHop = 128;
  virtual ~HopProcessor() = default;
  virtual void process_hop(const float* mic, const float* ref, float* out) = 0;
};

}  // namespace dtln
```

- [ ] **Step 2: Write the failing golden test** `tests/test_engine.cpp`

```cpp
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "check.hpp"
#include "dtln_engine.hpp"

static std::vector<float> read_f32(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  CHECK(f.good());
  const size_t bytes = size_t(f.tellg());
  f.seekg(0);
  std::vector<float> v(bytes / sizeof(float));
  f.read(reinterpret_cast<char*>(v.data()), std::streamsize(bytes));
  return v;
}

int main() {
  const char* md = std::getenv("DTLN_MODEL_DIR");
  const char* gd = std::getenv("DTLN_GOLDEN_DIR");
  if (!md || !*md || !gd || !*gd) SKIP("DTLN_MODEL_DIR / DTLN_GOLDEN_DIR not set");
  if (!std::ifstream(std::string(md) + "/dtln_aec_512_1.onnx")) SKIP("models not converted");

  // 1. A missing model directory fails with a message naming the directory.
  {
    dtln::DtlnEngine::Config bad;
    bad.model_dir = "/nonexistent/dtln-models";
    bool threw = false;
    try {
      dtln::DtlnEngine e(bad);
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("/nonexistent/dtln-models") != std::string::npos;
    }
    CHECK(threw);
  }

  // 2. The ONNX engine reproduces the TFLite reference (golden) output.
  const std::string g = gd;
  auto mic = read_f32(g + "/mic.f32"), ref = read_f32(g + "/ref.f32"), want = read_f32(g + "/out.f32");
  CHECK(mic.size() == ref.size() && mic.size() == want.size() && mic.size() % 128 == 0);
  dtln::DtlnEngine::Config cfg;
  cfg.model_dir = md;
  cfg.model_size = 512;
  dtln::DtlnEngine eng(cfg);
  std::vector<float> got(mic.size());
  for (size_t i = 0; i < mic.size(); i += 128) eng.process_hop(&mic[i], &ref[i], &got[i]);
  double sig = 0, err = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    sig += double(want[i]) * want[i];
    const double e = double(got[i]) - want[i];
    err += e * e;
  }
  const double snr = 10.0 * std::log10(sig / (err + 1e-30));
  std::fprintf(stderr, "ONNX vs TFLite golden: SNR %.1f dB\n", snr);
  CHECK(snr > 45.0);

  // 3. reset() restores the initial state: the same input gives the same output again.
  eng.reset();
  std::vector<float> again(mic.size());
  for (size_t i = 0; i < mic.size(); i += 128) eng.process_hop(&mic[i], &ref[i], &again[i]);
  for (size_t i = 0; i < got.size(); ++i) CHECK(again[i] == got[i]);
  return 0;
}
```

- [ ] **Step 3: Update the build** (`meson.build` append; `tests/meson.build` append)

`meson.build`:
```meson
ort = dependency('libonnxruntime', required: get_option('engine'))
if ort.found()
  engine = static_library('dtln_engine', 'src/dtln_engine.cpp',
    include_directories: inc, dependencies: [ort, core_dep], pic: true)
  engine_dep = declare_dependency(link_with: engine, include_directories: inc,
    dependencies: [ort, core_dep])
endif
```
(Place this block before `subdir('tests')`.)

`tests/meson.build` (append):
```meson
if ort.found()
  engine_test = executable('test_engine', 'test_engine.cpp', dependencies: engine_dep)
  test('engine', engine_test,
    env: {'DTLN_MODEL_DIR': get_option('test_model_dir'),
          'DTLN_GOLDEN_DIR': get_option('test_golden_dir')})
endif
```

- [ ] **Step 4: Run to verify failure**

Run: `meson setup build --reconfigure -Dtest_model_dir=$PWD/models -Dtest_golden_dir=$PWD/golden && ninja -C build`
Expected: FAIL (compile error: `dtln_engine.hpp` missing).

- [ ] **Step 5: Implement** `src/dtln_engine.hpp`

```cpp
#pragma once
#include <memory>
#include <string>

#include "hop_processor.hpp"

namespace dtln {

// DTLN-aec through ONNX Runtime. Output lags input by 384 samples (24 ms).
class DtlnEngine : public HopProcessor {
 public:
  struct Config {
    std::string model_dir = "/usr/share/spa-aec-dtln/models";
    int model_size = 512;  // 128, 256 or 512
    int threads = 1;
  };
  explicit DtlnEngine(const Config& cfg);  // throws std::runtime_error
  ~DtlnEngine() override;
  void process_hop(const float* mic, const float* ref, float* out) override;
  void reset();

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace dtln
```

- [ ] **Step 6: Implement** `src/dtln_engine.cpp`

```cpp
#include "dtln_engine.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "fft.hpp"

namespace dtln {
namespace {

constexpr size_t kBlock = 512, kBins = kBlock / 2 + 1, kHop = HopProcessor::kHop;

// One DTLN-aec model half, with pre-created tensors that alias our own buffers.
// Inputs are discovered by shape: the rank-4 tensor is the LSTM state; the other two are, in
// the model's own order, [signal, loopback]. Outputs are [result, state].
struct Half {
  std::unique_ptr<Ort::Session> session;
  std::string sig_name, state_name, lpb_name, res_name, new_state_name;
  size_t state_elems = 0;
  std::array<std::vector<float>, 2> state;  // double buffered: read one, write the other
  std::array<Ort::Value, 2> state_val{Ort::Value{nullptr}, Ort::Value{nullptr}};
  Ort::Value sig_val{nullptr}, lpb_val{nullptr}, res_val{nullptr};
  int cur = 0;
};

}  // namespace

struct DtlnEngine::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "spa-aec-dtln"};
  Ort::SessionOptions opts;
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Fft fft{kBlock};
  Half h1, h2;
  std::array<float, kBlock> in_buf{}, lpb_buf{}, out_buf{}, est{}, res2{};
  std::array<float, kBins> mag{}, lpb_mag{}, mask{};
  std::array<cf, kBins> spec{}, lpb_spec{};

  void load(Half& h, const std::string& path, size_t sig_elems, size_t lpb_elems,
            size_t res_elems) {
    if (!std::ifstream(path))
      throw std::runtime_error("spa-aec-dtln: cannot open model file " + path);
    try {
      h.session = std::make_unique<Ort::Session>(env, path.c_str(), opts);
    } catch (const Ort::Exception& e) {
      throw std::runtime_error("spa-aec-dtln: cannot load model " + path + ": " + e.what());
    }
    Ort::AllocatorWithDefaultOptions alloc;
    std::vector<std::string> others;
    for (size_t i = 0; i < h.session->GetInputCount(); ++i) {
      auto name = h.session->GetInputNameAllocated(i, alloc);
      auto shape = h.session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
      if (shape.size() == 4) {
        h.state_name = name.get();
        h.state_elems = 1;
        for (auto d : shape) h.state_elems *= size_t(d);
      } else {
        others.emplace_back(name.get());
      }
    }
    if (others.size() != 2 || h.state_name.empty())
      throw std::runtime_error("spa-aec-dtln: unexpected inputs in model " + path);
    h.sig_name = others[0];
    h.lpb_name = others[1];
    if (h.session->GetOutputCount() != 2)
      throw std::runtime_error("spa-aec-dtln: unexpected outputs in model " + path);
    h.res_name = h.session->GetOutputNameAllocated(0, alloc).get();
    h.new_state_name = h.session->GetOutputNameAllocated(1, alloc).get();
    for (auto& s : h.state) s.assign(h.state_elems, 0.f);
    // Shapes: state is [1,2,N,2]; the rest are [1,1,*].
    auto state_shape = h.session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    (void)state_shape;
    std::vector<int64_t> st_shape;
    for (size_t i = 0; i < h.session->GetInputCount(); ++i) {
      auto sh = h.session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
      if (sh.size() == 4) st_shape = sh;
    }
    for (int k = 0; k < 2; ++k)
      h.state_val[size_t(k)] = Ort::Value::CreateTensor<float>(
          mem, h.state[size_t(k)].data(), h.state_elems, st_shape.data(), st_shape.size());
    (void)sig_elems; (void)lpb_elems; (void)res_elems;
  }

  // Run one half. `sig`, `lpb`, `res` point at our own buffers, bound once in bind().
  void run(Half& h) {
    const char* in_names[3] = {h.sig_name.c_str(), h.state_name.c_str(), h.lpb_name.c_str()};
    const OrtValue* in_vals[3] = {h.sig_val, h.state_val[size_t(h.cur)], h.lpb_val};
    const char* out_names[2] = {h.res_name.c_str(), h.new_state_name.c_str()};
    OrtValue* out_vals[2] = {h.res_val, h.state_val[size_t(1 - h.cur)]};
    Ort::ThrowOnError(Ort::GetApi().Run(*h.session, nullptr, in_names, in_vals, 3, out_names, 2,
                                        out_vals));
    h.cur = 1 - h.cur;
  }

  void bind() {
    const std::array<int64_t, 3> bins{1, 1, int64_t(kBins)}, blk{1, 1, int64_t(kBlock)};
    h1.sig_val = Ort::Value::CreateTensor<float>(mem, mag.data(), kBins, bins.data(), 3);
    h1.lpb_val = Ort::Value::CreateTensor<float>(mem, lpb_mag.data(), kBins, bins.data(), 3);
    h1.res_val = Ort::Value::CreateTensor<float>(mem, mask.data(), kBins, bins.data(), 3);
    h2.sig_val = Ort::Value::CreateTensor<float>(mem, est.data(), kBlock, blk.data(), 3);
    h2.lpb_val = Ort::Value::CreateTensor<float>(mem, lpb_buf.data(), kBlock, blk.data(), 3);
    h2.res_val = Ort::Value::CreateTensor<float>(mem, res2.data(), kBlock, blk.data(), 3);
  }
};

DtlnEngine::DtlnEngine(const Config& cfg) : p_(std::make_unique<Impl>()) {
  if (cfg.model_size != 128 && cfg.model_size != 256 && cfg.model_size != 512)
    throw std::runtime_error("spa-aec-dtln: model size must be 128, 256 or 512");
  p_->opts.SetIntraOpNumThreads(std::max(1, cfg.threads));
  p_->opts.SetInterOpNumThreads(1);
  p_->opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
  p_->opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  p_->opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
  const std::string base = cfg.model_dir + "/dtln_aec_" + std::to_string(cfg.model_size);
  p_->load(p_->h1, base + "_1.onnx", kBins, kBins, kBins);
  p_->load(p_->h2, base + "_2.onnx", kBlock, kBlock, kBlock);
  p_->bind();
}

DtlnEngine::~DtlnEngine() = default;

void DtlnEngine::reset() {
  for (Half* h : {&p_->h1, &p_->h2}) {
    for (auto& s : h->state) std::fill(s.begin(), s.end(), 0.f);
    h->cur = 0;
  }
  p_->in_buf.fill(0.f);
  p_->lpb_buf.fill(0.f);
  p_->out_buf.fill(0.f);
}

void DtlnEngine::process_hop(const float* mic, const float* ref, float* out) {
  Impl& p = *p_;
  // Shift the analysis windows and append the new hop.
  std::memmove(p.in_buf.data(), p.in_buf.data() + kHop, (kBlock - kHop) * sizeof(float));
  std::memcpy(p.in_buf.data() + (kBlock - kHop), mic, kHop * sizeof(float));
  std::memmove(p.lpb_buf.data(), p.lpb_buf.data() + kHop, (kBlock - kHop) * sizeof(float));
  std::memcpy(p.lpb_buf.data() + (kBlock - kHop), ref, kHop * sizeof(float));

  // Part 1: magnitude spectra in, mask out.
  p.fft.rfft(p.in_buf.data(), p.spec.data());
  p.fft.rfft(p.lpb_buf.data(), p.lpb_spec.data());
  for (size_t k = 0; k < kBins; ++k) {
    p.mag[k] = std::abs(p.spec[k]);
    p.lpb_mag[k] = std::abs(p.lpb_spec[k]);
  }
  p.run(p.h1);
  for (size_t k = 0; k < kBins; ++k) p.spec[k] *= p.mask[k];
  p.fft.irfft(p.spec.data(), p.est.data());

  // Part 2: masked time-domain block + loopback window in, enhanced block out; overlap-add.
  p.run(p.h2);
  std::memmove(p.out_buf.data(), p.out_buf.data() + kHop, (kBlock - kHop) * sizeof(float));
  std::memset(p.out_buf.data() + (kBlock - kHop), 0, kHop * sizeof(float));
  for (size_t i = 0; i < kBlock; ++i) p.out_buf[i] += p.res2[i];
  std::memcpy(out, p.out_buf.data(), kHop * sizeof(float));
}

}  // namespace dtln
```

- [ ] **Step 7: Run the tests**

Run: `meson setup build --reconfigure -Dtest_model_dir=$PWD/models -Dtest_golden_dir=$PWD/golden && ninja -C build && meson test -C build --print-errorlogs`
Expected: PASS for `engine`, with `ONNX vs TFLite golden: SNR` above 45 dB on stderr (the spike measured 57.8 dB on a real recording). Without the two directories set, `engine` reports SKIP.

If SNR is far lower, debug the input mapping first: print `sig_name`/`lpb_name` and compare them with `tools` output of `onnxruntime.InferenceSession(...).get_inputs()`; the first non-state input must be the signal and the second the loopback.

- [ ] **Step 8: Commit**

```bash
git add -A
git commit -m "Add DTLN-aec ONNX engine with golden test against TFLite

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
```

---

### Task 7: AecProcessor (resample, align, run hops, bypass on overrun)

**Files:**
- Create: `src/processor.hpp`, `src/processor.cpp`, `tests/test_processor.cpp`
- Modify: `meson.build` (add `'src/processor.cpp'` to `core_sources`), `tests/meson.build` (add `'processor'`)

**Interfaces:**
- Consumes: `Resampler` (Task 3), `DelayTracker`, `RefDelay`, `Fifo` (Task 4), `HopProcessor` (Task 6).
- Produces:
  ```cpp
  class dtln::AecProcessor {
   public:
    struct Options { int fixed_delay_ms = -1; /* -1 = auto */ int max_delay_ms = 200; };
    AecProcessor(unsigned rate, std::unique_ptr<HopProcessor> hop, const Options& opt);
    void process(const float* mic, const float* ref, float* out, size_t n); // mono, graph rate, any n
    uint64_t overruns() const;      // hops that were bypassed
    uint64_t underruns() const;     // output samples that had to be zero-filled
    int delay_samples16k() const;   // delay currently applied to the reference
  };
  ```
  `process` is deterministic and chunk-invariant for a deterministic `HopProcessor`. Total latency is the hop processor's own latency plus about 1024 samples at the graph rate (output priming). The bypass path outputs the mic delayed by 384 samples so it stays time-aligned with processed hops.

- [ ] **Step 1: Write the failing tests** `tests/test_processor.cpp`

```cpp
#include <chrono>
#include <cmath>
#include <memory>
#include <random>
#include <thread>
#include <vector>

#include "check.hpp"
#include "hop_processor.hpp"
#include "processor.hpp"

namespace {

// Echo-free fake: output the microphone unchanged (zero extra latency).
struct IdentityHop : dtln::HopProcessor {
  void process_hop(const float* mic, const float*, float* out) override {
    for (size_t i = 0; i < kHop; ++i) out[i] = mic[i];
  }
};
// Slow fake: sleeps longer than the 8 ms hop budget.
struct SlowHop : dtln::HopProcessor {
  void process_hop(const float* mic, const float*, float* out) override {
    std::this_thread::sleep_for(std::chrono::milliseconds(12));
    for (size_t i = 0; i < kHop; ++i) out[i] = 0.f;  // distinguishable from the bypass path
    (void)mic;
  }
};

std::vector<float> noise(size_t n, unsigned seed, float amp = 0.3f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d(0.f, amp);
  std::vector<float> x(n);
  for (auto& v : x) v = d(rng);
  return x;
}

std::vector<float> run_chunked(unsigned rate, const std::vector<float>& mic,
                               const std::vector<float>& ref, size_t chunk0) {
  dtln::AecProcessor p(rate, std::make_unique<IdentityHop>(), {});
  std::vector<float> out(mic.size());
  size_t pos = 0, chunk = chunk0;
  while (pos < mic.size()) {
    size_t n = std::min(chunk, mic.size() - pos);
    p.process(mic.data() + pos, ref.data() + pos, out.data() + pos, n);
    pos += n;
    if (chunk0 != 480) chunk = chunk * 7 % 1500 + 1;
  }
  return out;
}

}  // namespace

int main() {
  const unsigned rate = 48000;

  // 1. Chunk invariance: any chunking gives bit-identical output.
  {
    auto mic = noise(rate * 2, 1), ref = noise(rate * 2, 2);
    auto a = run_chunked(rate, mic, ref, 1024);
    auto b = run_chunked(rate, mic, ref, 1);
    auto c = run_chunked(rate, mic, ref, 333);
    for (size_t i = 0; i < a.size(); ++i) {
      CHECK(a[i] == b[i]);
      CHECK(a[i] == c[i]);
    }
  }

  // 2. A 1 kHz tone passes through with unity gain once the pipeline is primed, and the
  //    steady state never underruns with 10 ms callbacks.
  {
    std::vector<float> mic(rate * 2), ref(rate * 2, 0.f), out(rate * 2);
    for (size_t i = 0; i < mic.size(); ++i)
      mic[i] = float(0.5 * std::sin(2.0 * M_PI * 1000.0 * double(i) / rate));
    dtln::AecProcessor p(rate, std::make_unique<IdentityHop>(), {});
    for (size_t pos = 0; pos + 480 <= mic.size(); pos += 480)
      p.process(&mic[pos], &ref[pos], &out[pos], 480);
    double s = 0;
    for (size_t i = rate; i < rate * 2 - 480; ++i) s += double(out[i]) * out[i];
    CHECK_NEAR(std::sqrt(s / double(rate - 480)), 0.5 / std::sqrt(2.0), 0.01);
    CHECK(p.underruns() == 0);
    CHECK(p.overruns() == 0);
  }

  // 3. The tracker finds the echo delay: ref delayed by 800 samples @16k (50 ms) in the mic.
  {
    const size_t n = rate * 6;
    auto ref = noise(n, 3);
    std::vector<float> mic(n, 0.f);
    const size_t lag48 = 2400;  // 50 ms at 48 kHz
    for (size_t i = lag48; i < n; ++i) mic[i] = ref[i - lag48];
    std::vector<float> out(n);
    dtln::AecProcessor p(rate, std::make_unique<IdentityHop>(), {});
    for (size_t pos = 0; pos + 480 <= n; pos += 480)
      p.process(&mic[pos], &ref[pos], &out[pos], 480);
    CHECK(std::abs(p.delay_samples16k() - 800) <= 2);
  }

  // 4. A fixed delay overrides the tracker.
  {
    dtln::AecProcessor::Options o;
    o.fixed_delay_ms = 30;
    dtln::AecProcessor p(rate, std::make_unique<IdentityHop>(), o);
    CHECK(p.delay_samples16k() == 480);
  }

  // 5. A hop processor that is too slow is bypassed instead of blocking; the bypass emits
  //    the (aligned) microphone, so the output is not all zeros.
  {
    const size_t n = rate;  // 1 s of audio: ~125 hops of 12 ms would take 1.5 s
    auto mic = noise(n, 4), ref = noise(n, 5);
    std::vector<float> out(n);
    dtln::AecProcessor p(rate, std::make_unique<SlowHop>(), {});
    for (size_t pos = 0; pos + 480 <= n; pos += 480)
      p.process(&mic[pos], &ref[pos], &out[pos], 480);
    CHECK(p.overruns() > 10);
    double e = 0;
    for (size_t i = n / 2; i < n; ++i) e += double(out[i]) * out[i];
    CHECK(e > 0.0);
  }
  return 0;
}
```

- [ ] **Step 2: Run to verify failure**

Run: `ninja -C build`
Expected: FAIL (compile error: `processor.hpp` missing).

- [ ] **Step 3: Implement** `src/processor.hpp`

```cpp
#pragma once
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

#include "delay.hpp"
#include "fifo.hpp"
#include "hop_processor.hpp"
#include "resampler.hpp"

namespace dtln {

// Mono echo canceller front end: graph rate <-> 16 kHz, delay alignment, hop scheduling and
// overrun bypass around a HopProcessor.
class AecProcessor {
 public:
  struct Options {
    int fixed_delay_ms = -1;  // -1: estimate automatically
    int max_delay_ms = 200;
  };
  AecProcessor(unsigned rate, std::unique_ptr<HopProcessor> hop, const Options& opt);
  void process(const float* mic, const float* ref, float* out, size_t n);
  uint64_t overruns() const { return overruns_; }
  uint64_t underruns() const { return underruns_; }
  int delay_samples16k() const;

 private:
  void process_chunk(const float* mic, const float* ref, float* out, size_t n);

  unsigned rate_;
  std::unique_ptr<HopProcessor> hop_;
  Options opt_;
  Resampler down_mic_, down_ref_, up_;
  DelayTracker tracker_;
  RefDelay ref_delay_, mic_pass_;
  Fifo mic16_, ref16_, out16_, out_fifo_;
  std::vector<float> tmp_a_, tmp_b_, tmp_c_;
  std::vector<float> aligned_, passthru_, hop_out_;
  double debt_ms_ = 0.0;
  uint64_t overruns_ = 0, underruns_ = 0;
  int fixed_delay_samples_ = -1;
};

}  // namespace dtln
```

- [ ] **Step 4: Implement** `src/processor.cpp`

```cpp
#include "processor.hpp"

#include <algorithm>
#include <cmath>

namespace dtln {
namespace {
constexpr unsigned kEngineRate = 16000;
constexpr size_t kMaxChunk = 4096;      // graph-rate samples handled per internal step
constexpr size_t kModelLatency = 384;   // DTLN output lags input by 384 samples @16 kHz
constexpr double kHopBudgetMs = 1000.0 * double(HopProcessor::kHop) / double(kEngineRate);
}  // namespace

AecProcessor::AecProcessor(unsigned rate, std::unique_ptr<HopProcessor> hop, const Options& opt)
    : rate_(rate), hop_(std::move(hop)), opt_(opt), down_mic_(rate, kEngineRate),
      down_ref_(rate, kEngineRate), up_(kEngineRate, rate),
      tracker_(int(kEngineRate / 1000 * size_t(opt.max_delay_ms))),
      ref_delay_(size_t(kEngineRate / 1000 * size_t(opt.max_delay_ms))), mic_pass_(kModelLatency),
      mic16_(1 << 16), ref16_(1 << 16), out16_(1 << 16), out_fifo_(1 << 18),
      aligned_(HopProcessor::kHop), passthru_(HopProcessor::kHop), hop_out_(HopProcessor::kHop) {
  tmp_a_.reserve(1 << 16);
  tmp_b_.reserve(1 << 16);
  tmp_c_.reserve(1 << 16);
  if (opt.fixed_delay_ms >= 0) fixed_delay_samples_ = int(kEngineRate / 1000) * opt.fixed_delay_ms;
  // Prime the output so a steady stream of callbacks never underruns.
  const size_t prime = size_t(std::llround(1024.0 * double(rate) / 48000.0));
  std::vector<float> zeros(prime, 0.f);
  out_fifo_.push(zeros.data(), zeros.size());
}

int AecProcessor::delay_samples16k() const {
  return fixed_delay_samples_ >= 0 ? fixed_delay_samples_ : tracker_.lag();
}

void AecProcessor::process(const float* mic, const float* ref, float* out, size_t n) {
  for (size_t off = 0; off < n; off += kMaxChunk)
    process_chunk(mic + off, ref + off, out + off, std::min(kMaxChunk, n - off));
}

void AecProcessor::process_chunk(const float* mic, const float* ref, float* out, size_t n) {
  down_mic_.process(mic, n, tmp_a_);
  down_ref_.process(ref, n, tmp_b_);
  mic16_.push(tmp_a_.data(), tmp_a_.size());
  ref16_.push(tmp_b_.data(), tmp_b_.size());

  const size_t hop = HopProcessor::kHop;
  while (mic16_.size() >= hop && ref16_.size() >= hop) {
    tracker_.push(mic16_.data(), ref16_.data(), hop);
    const int lag = delay_samples16k();
    ref_delay_.process(ref16_.data(), aligned_.data(), hop, size_t(lag));
    // Keep the bypass path time-aligned with the model's own latency.
    mic_pass_.process(mic16_.data(), passthru_.data(), hop, kModelLatency);

    if (debt_ms_ > 2.0 * kHopBudgetMs) {
      // Falling behind real time: skip inference for this hop and give the debt time to drain.
      std::copy(passthru_.begin(), passthru_.end(), hop_out_.begin());
      debt_ms_ -= kHopBudgetMs;
      ++overruns_;
    } else {
      const auto t0 = std::chrono::steady_clock::now();
      hop_->process_hop(mic16_.data(), aligned_.data(), hop_out_.data());
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
      debt_ms_ = std::max(0.0, debt_ms_ + ms - kHopBudgetMs);
    }
    out16_.push(hop_out_.data(), hop);
    mic16_.pop(hop);
    ref16_.pop(hop);
  }

  up_.process(out16_.data(), out16_.size(), tmp_c_);
  out16_.pop(out16_.size());
  out_fifo_.push(tmp_c_.data(), tmp_c_.size());

  const size_t have = std::min(n, out_fifo_.size());
  std::copy(out_fifo_.data(), out_fifo_.data() + have, out);
  out_fifo_.pop(have);
  if (have < n) {
    std::fill(out + have, out + n, 0.f);
    underruns_ += n - have;
  }
}

}  // namespace dtln
```

- [ ] **Step 5: Register the files**

`meson.build` `core_sources`: add `'src/processor.cpp'`. `tests/meson.build`: `unit_tests = ['fft', 'resampler', 'delay', 'processor']`.

- [ ] **Step 6: Run the tests**

Run: `ninja -C build && meson test -C build --print-errorlogs`
Expected: PASS (`fft`, `resampler`, `delay`, `processor`, and `engine` or SKIP).

Common failure to expect: test 1 (chunk invariance) fails if any FIFO or resampler step depends on the chunk size; test 5 needs the bypass trigger `debt_ms_ > 2 * budget`; if `overruns()` stays low, check that `debt_ms_` accumulates `ms - kHopBudgetMs` per slow hop (12 ms - 8 ms = 4 ms per hop).

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "Add AecProcessor: resampling, delay alignment, hop scheduling, overrun bypass

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
```

---

### Task 8: Config parsing and the real shim

**Files:**
- Create: `src/config.hpp`, `src/config.cpp`, `tests/test_config.cpp`
- Modify: `src/aec_plugin.cpp` (replace entirely), `meson.build`, `tests/meson.build`, `docs/alignment.md` (note that the probe was removed)

**Interfaces:**
- Consumes: `AecProcessor`, `DtlnEngine`.
- Produces:
  ```cpp
  struct dtln::PluginConfig {
    int model = 512; int threads = 1; int delay_ms = -1; // -1 = auto
    std::string model_dir = "/usr/share/spa-aec-dtln/models";
    std::string provider = "cpu";
  };
  // Returns true on success; on failure returns false and sets `err` to a message.
  bool dtln::parse_config(const std::vector<std::pair<std::string, std::string>>& kv,
                          PluginConfig& out, std::string& err);
  ```
  Unknown keys without the `dtln.` prefix are ignored (the module may pass other keys); unknown `dtln.*` keys are an error.

- [ ] **Step 1: Write the failing config test** `tests/test_config.cpp`

```cpp
#include <string>
#include <utility>
#include <vector>

#include "check.hpp"
#include "config.hpp"

using KV = std::vector<std::pair<std::string, std::string>>;

int main() {
  std::string err;
  dtln::PluginConfig c;

  // Defaults.
  CHECK(dtln::parse_config({}, c, err));
  CHECK(c.model == 512 && c.threads == 1 && c.delay_ms == -1 && c.provider == "cpu");

  // Valid values.
  c = {};
  CHECK(dtln::parse_config({{"dtln.model", "256"}, {"dtln.threads", "2"}, {"dtln.delay_ms", "45"},
                            {"dtln.model_dir", "/x"}, {"dtln.provider", "cpu"}}, c, err));
  CHECK(c.model == 256 && c.threads == 2 && c.delay_ms == 45 && c.model_dir == "/x");

  // "auto" delay and foreign keys are accepted.
  c = {};
  CHECK(dtln::parse_config({{"dtln.delay_ms", "auto"}, {"webrtc.gain_control", "false"}}, c, err));
  CHECK(c.delay_ms == -1);

  // Rejections carry a message naming the key.
  for (const KV& bad : {KV{{"dtln.model", "300"}}, KV{{"dtln.threads", "0"}},
                        KV{{"dtln.delay_ms", "-5"}}, KV{{"dtln.delay_ms", "abc"}},
                        KV{{"dtln.provider", "rocm"}}, KV{{"dtln.nonsense", "1"}}}) {
    c = {};
    err.clear();
    CHECK(!dtln::parse_config(bad, c, err));
    CHECK(err.find(bad[0].first) != std::string::npos);
  }
  return 0;
}
```

- [ ] **Step 2: Implement** `src/config.hpp` and `src/config.cpp`

`src/config.hpp`:
```cpp
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace dtln {

struct PluginConfig {
  int model = 512;
  int threads = 1;
  int delay_ms = -1;  // -1 = estimate automatically
  std::string model_dir = "/usr/share/spa-aec-dtln/models";
  std::string provider = "cpu";
};

bool parse_config(const std::vector<std::pair<std::string, std::string>>& kv, PluginConfig& out,
                  std::string& err);

}  // namespace dtln
```

`src/config.cpp`:
```cpp
#include "config.hpp"

#include <cerrno>
#include <cstdlib>

namespace dtln {
namespace {
bool to_int(const std::string& s, long& v) {
  if (s.empty()) return false;
  char* end = nullptr;
  errno = 0;
  v = std::strtol(s.c_str(), &end, 10);
  return errno == 0 && end && *end == '\0';
}
}  // namespace

bool parse_config(const std::vector<std::pair<std::string, std::string>>& kv, PluginConfig& out,
                  std::string& err) {
  for (const auto& [k, v] : kv) {
    long n = 0;
    if (k == "dtln.model") {
      if (!to_int(v, n) || (n != 128 && n != 256 && n != 512)) {
        err = "dtln.model must be 128, 256 or 512 (got '" + v + "')";
        return false;
      }
      out.model = int(n);
    } else if (k == "dtln.threads") {
      if (!to_int(v, n) || n < 1 || n > 64) {
        err = "dtln.threads must be an integer from 1 to 64 (got '" + v + "')";
        return false;
      }
      out.threads = int(n);
    } else if (k == "dtln.delay_ms") {
      if (v == "auto") {
        out.delay_ms = -1;
      } else if (to_int(v, n) && n >= 0 && n <= 1000) {
        out.delay_ms = int(n);
      } else {
        err = "dtln.delay_ms must be 'auto' or an integer from 0 to 1000 (got '" + v + "')";
        return false;
      }
    } else if (k == "dtln.model_dir") {
      out.model_dir = v;
    } else if (k == "dtln.provider") {
      if (v != "cpu") {
        err = "dtln.provider only supports 'cpu' in this version (got '" + v + "')";
        return false;
      }
      out.provider = v;
    } else if (k.rfind("dtln.", 0) == 0) {
      err = "unknown option " + k;
      return false;
    }
  }
  return true;
}

}  // namespace dtln
```

Register: `core_sources` add `'src/config.cpp'`; `tests/meson.build` `unit_tests` add `'config'`.

- [ ] **Step 3: Run the config test**

Run: `ninja -C build && meson test -C build config --print-errorlogs`
Expected: PASS.

- [ ] **Step 4: Replace the shim** `src/aec_plugin.cpp` (full file; the probe is gone)

```cpp
// SPA audio AEC plugin: DTLN-aec through ONNX Runtime. Mono processing; any channel layout is
// downmixed (rec, play) and the result is written to every output channel.
#include <spa/interfaces/audio/aec.h>
#include <spa/param/audio/raw.h>
#include <spa/support/log.h>
#include <spa/support/plugin.h>
#include <spa/utils/defs.h>
#include <spa/utils/dict.h>
#include <spa/utils/hook.h>
#include <spa/utils/names.h>
#include <spa/utils/string.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "config.hpp"
#include "dtln_engine.hpp"
#include "processor.hpp"

namespace {

constexpr uint32_t kScratch = 4096;

struct State {
  std::unique_ptr<dtln::AecProcessor> proc;
  uint32_t rate = 48000, rec_ch = 1, play_ch = 1, out_ch = 1;
  std::vector<float> mic, ref, out;
  uint64_t last_overruns = 0;
};

struct Impl {
  struct spa_handle handle;
  struct spa_audio_aec aec;
  struct spa_log* log;
  struct spa_hook_list hooks;
  State* st;
};

int impl_add_listener(void* object, struct spa_hook* listener,
                      const struct spa_audio_aec_events* events, void* data) {
  auto* self = static_cast<Impl*>(object);
  spa_hook_list_append(&self->hooks, listener, events, data);
  return 0;
}

int impl_init2(void* object, const struct spa_dict* args, struct spa_audio_info_raw* play,
               struct spa_audio_info_raw* rec, struct spa_audio_info_raw* out) {
  auto* self = static_cast<Impl*>(object);
  State& st = *self->st;

  std::vector<std::pair<std::string, std::string>> kv;
  if (args) {
    const struct spa_dict_item* it;
    spa_dict_for_each(it, args) kv.emplace_back(it->key, it->value ? it->value : "");
  }
  dtln::PluginConfig cfg;
  std::string err;
  if (!dtln::parse_config(kv, cfg, err)) {
    spa_log_error(self->log, "spa-aec-dtln: %s", err.c_str());
    return -EINVAL;
  }
  st.rate = rec->rate;
  if (st.rate < 8000 || st.rate > 192000) {
    spa_log_error(self->log, "spa-aec-dtln: unsupported sample rate %u", st.rate);
    return -EINVAL;
  }
  st.rec_ch = std::max<uint32_t>(1, rec->channels);
  st.play_ch = std::max<uint32_t>(1, play->channels);
  st.out_ch = std::max<uint32_t>(1, out->channels ? out->channels : rec->channels);
  if (st.rec_ch > SPA_AUDIO_MAX_CHANNELS || st.play_ch > SPA_AUDIO_MAX_CHANNELS ||
      st.out_ch > SPA_AUDIO_MAX_CHANNELS) {
    spa_log_error(self->log, "spa-aec-dtln: unsupported channel layout");
    return -EINVAL;
  }
  try {
    dtln::DtlnEngine::Config ec;
    ec.model_dir = cfg.model_dir;
    ec.model_size = cfg.model;
    ec.threads = cfg.threads;
    dtln::AecProcessor::Options po;
    po.fixed_delay_ms = cfg.delay_ms;
    st.proc = std::make_unique<dtln::AecProcessor>(st.rate, std::make_unique<dtln::DtlnEngine>(ec), po);
  } catch (const std::exception& e) {
    spa_log_error(self->log, "%s (model dir: %s)", e.what(), cfg.model_dir.c_str());
    return -ENOENT;
  }
  st.mic.assign(kScratch, 0.f);
  st.ref.assign(kScratch, 0.f);
  st.out.assign(kScratch, 0.f);
  spa_log_info(self->log, "spa-aec-dtln: model %d, rate %u, rec %u ch, play %u ch, out %u ch",
               cfg.model, st.rate, st.rec_ch, st.play_ch, st.out_ch);
  return 0;
}

int impl_init(void* object, const struct spa_dict* args, const struct spa_audio_info_raw* info) {
  struct spa_audio_info_raw a = *info, b = *info, c = *info;
  return impl_init2(object, args, &a, &b, &c);
}

int impl_run(void* object, const float* rec[], const float* play[], float* out[], uint32_t n) {
  auto* self = static_cast<Impl*>(object);
  State& st = *self->st;
  if (!st.proc) return -EIO;
  for (uint32_t off = 0; off < n; off += kScratch) {
    const uint32_t m = std::min(kScratch, n - off);
    for (uint32_t i = 0; i < m; ++i) {
      float r = 0.f, p = 0.f;
      for (uint32_t c = 0; c < st.rec_ch; ++c) r += rec[c][off + i];
      for (uint32_t c = 0; c < st.play_ch; ++c) p += play[c][off + i];
      st.mic[i] = r / float(st.rec_ch);
      st.ref[i] = p / float(st.play_ch);
    }
    st.proc->process(st.mic.data(), st.ref.data(), st.out.data(), m);
    for (uint32_t c = 0; c < st.out_ch; ++c) std::memcpy(out[c] + off, st.out.data(), m * sizeof(float));
  }
  return 0;
}

int impl_set_props(void*, const struct spa_dict*) { return 0; }
int impl_activate(void*) { return 0; }
int impl_deactivate(void*) { return 0; }

const struct spa_audio_aec_methods impl_aec = {
    SPA_VERSION_AUDIO_AEC_METHODS,
    impl_add_listener,
    impl_init,
    impl_run,
    impl_set_props,
    impl_activate,
    impl_deactivate,
    nullptr,  // enum_props
    nullptr,  // get_params
    nullptr,  // set_params
    impl_init2,
};

int impl_get_interface(struct spa_handle* handle, const char* type, void** interface) {
  auto* self = reinterpret_cast<Impl*>(handle);
  if (spa_streq(type, SPA_TYPE_INTERFACE_AUDIO_AEC)) {
    *interface = &self->aec;
    return 0;
  }
  return -ENOENT;
}

int impl_clear(struct spa_handle* handle) {
  auto* self = reinterpret_cast<Impl*>(handle);
  if (self->st) {
    if (self->st->proc)
      spa_log_info(self->log, "spa-aec-dtln: closing, %llu overrun hops, %llu underrun samples",
                   (unsigned long long)self->st->proc->overruns(),
                   (unsigned long long)self->st->proc->underruns());
    delete self->st;
    self->st = nullptr;
  }
  return 0;
}

size_t impl_get_size(const struct spa_handle_factory*, const struct spa_dict*) { return sizeof(Impl); }

int impl_init_handle(const struct spa_handle_factory*, struct spa_handle* handle,
                     const struct spa_dict*, const struct spa_support* support, uint32_t n_support) {
  auto* self = reinterpret_cast<Impl*>(handle);
  self->handle.version = SPA_VERSION_HANDLE;
  self->handle.get_interface = impl_get_interface;
  self->handle.clear = impl_clear;
  self->log = static_cast<struct spa_log*>(spa_support_find(support, n_support, SPA_TYPE_INTERFACE_Log));
  spa_hook_list_init(&self->hooks);
  self->aec.iface = SPA_INTERFACE_INIT(SPA_TYPE_INTERFACE_AUDIO_AEC, SPA_VERSION_AUDIO_AEC,
                                       &impl_aec, self);
  self->aec.name = "dtln";
  self->aec.info = nullptr;
  self->aec.latency = "1024/48000";
  self->st = new (std::nothrow) State();
  return self->st ? 0 : -ENOMEM;
}

const struct spa_interface_info impl_interfaces[] = {{SPA_TYPE_INTERFACE_AUDIO_AEC}};

int impl_enum_interface_info(const struct spa_handle_factory*, const struct spa_interface_info** info,
                             uint32_t* index) {
  if (*index >= SPA_N_ELEMENTS(impl_interfaces)) return 0;
  *info = &impl_interfaces[(*index)++];
  return 1;
}

const struct spa_handle_factory impl_factory = {
    SPA_VERSION_HANDLE_FACTORY, "spa.aec.dtln", nullptr, impl_get_size,
    impl_init_handle,           impl_enum_interface_info,
};

}  // namespace

extern "C" SPA_EXPORT int spa_handle_factory_enum(const struct spa_handle_factory** factory,
                                                  uint32_t* index) {
  if (*index != 0) return 0;
  *factory = &impl_factory;
  (*index)++;
  return 1;
}
```

- [ ] **Step 5: Update the plugin target in `meson.build`**

Replace the plugin block (from Task 2) with:
```meson
spa = dependency('libspa-0.2', required: get_option('plugin'))
if spa.found() and ort.found()
  spa_plugindir = spa.get_variable(pkgconfig: 'plugindir',
    default_value: get_option('prefix') / get_option('libdir') / 'spa-0.2')
  shared_module('spa-aec-dtln', 'src/aec_plugin.cpp',
    name_prefix: 'lib',
    dependencies: [engine_dep, spa],
    gnu_symbol_visibility: 'hidden',
    install: true,
    install_dir: spa_plugindir / 'aec')
  install_subdir('models', install_dir: get_option('datadir') / 'spa-aec-dtln',
    exclude_directories: ['tflite'], strip_directory: false)
endif
```
and add `'src/config.cpp'` to `core_sources` if not yet there. The `install_subdir('models')` line installs the converted ONNX models to `<prefix>/share/spa-aec-dtln/models`; it requires `models/` to exist at install time (Task 5 creates it).

- [ ] **Step 6: Build, then load the real plugin side by side with your live chain**

```bash
ninja -C build && meson test -C build --print-errorlogs
! sudo meson install -C build
```
Then load a test instance (it does not touch your live config; node names are different):
```bash
ID=$(pw-cli load-module libpipewire-module-echo-cancel '{ library.name = aec/libspa-aec-dtln aec.args = { dtln.model = 512 } capture.props = { node.name = "dtln-test-capture" } source.props = { node.name = "dtln-test-source" } sink.props = { node.name = "dtln-test-sink" } playback.props = { node.name = "dtln-test-playback" } }' | grep -o 'id: [0-9]*' | head -1 | cut -d' ' -f2)
echo "module id: $ID"; sleep 2
journalctl --user -u pipewire -n 20 --no-pager | grep -i "spa-aec-dtln"
pw-record --target dtln-test-source /tmp/dtln-test.wav & sleep 6; kill %1
pw-cli unload-module "$ID"
```
Expected: the log shows `spa-aec-dtln: model 512, rate 48000, ...`, `/tmp/dtln-test.wav` is a non-empty recording, and the module unloads cleanly. Negative checks: loading with `aec.args = { dtln.model_dir = /nonexistent }` must log an error that names `/nonexistent` and refuse to load; `dtln.model = 300` must log `dtln.model must be 128, 256 or 512`.

- [ ] **Step 7: Note the probe removal in `docs/alignment.md`**

Append: `Update: the probe (dtln.probe_dir) was removed in the real shim; the measurement above stays valid for the module version tested (<pipewire version>).`

- [ ] **Step 8: Commit**

```bash
git add -A
git commit -m "Add config parsing and the real SPA shim wired to the DTLN processor

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
```

---

### Task 9: Double-talk benchmark and README

The benchmark reproduces the measurement that motivated the project, using synthetic voices so no recordings of real people are committed. It reuses the prototype harness from the design phase.

**Files:**
- Create: `bench/make_stimuli.sh`, `bench/trial.sh`, `bench/score.py`, `bench/README.md`, `README.md`

**Interfaces:**
- Consumes: the installed plugin (`libspa-aec-dtln.so`) and, for comparison, `libspa-aec-webrtc`.
- Produces: `bench/score.py` prints, per engine, the per-band change of the near-end voice during double talk, the distortion and the caller leak; plus echo removal in caller-only segments.

- [ ] **Step 1: Write the stimuli generator** `bench/make_stimuli.sh`

```bash
#!/usr/bin/env bash
# Generates synthetic near-end ("you") and far-end ("caller") speech with Piper TTS.
# Requires piper-tts and a voice, e.g. the Arch packages piper-tts and piper-voices-en-us.
set -euo pipefail
out="${1:-bench/stimuli}"; mkdir -p "$out"
far_voice="${FAR_VOICE:-/usr/share/piper-voices/en/en_US/ryan/high/en_US-ryan-high.onnx}"
near_voice="${NEAR_VOICE:-/usr/share/piper-voices/en/en_US/lessac/high/en_US-lessac-high.onnx}"
say() { echo "$3" | piper-tts -m "$1" --sentence-silence 0.3 -f "$out/$2.raw.wav" >/dev/null 2>&1
        ffmpeg -loglevel error -y -i "$out/$2.raw.wav" -ar 48000 -ac 1 "$out/$2.wav"; rm "$out/$2.raw.wav"; }
say "$far_voice"  far  "Okay, let me walk you through the numbers for the next quarter. Revenue is expected to grow by about ten percent, mostly from the new enterprise contracts. Costs will rise as we hire more engineers, and we also need to budget for cloud infrastructure and support tooling. The main risk is the delay in the partner integration, which could push some of the revenue into the following quarter. I would like to hear your thoughts before we finalise anything, so please stop me if something looks wrong."
say "$near_voice" near "Thanks for that. I have a question about the hiring plan before we commit to the budget. Can we confirm how many engineers start in the first month, and who is going to handle onboarding for them?"
echo "stimuli in $out"
```

- [ ] **Step 2: Write the trial runner** `bench/trial.sh`

Adapt the harness used in the design phase: copy `/tmp/claude-1000/s/440454659814/scratchpad/aec/exp/trial.sh` to `bench/trial.sh` (if that scratch copy is gone, write the script from this description) and change it as follows. It must: (a) load a null sink `mixbus` (mono) and a loopback from the real mic into it; (b) load the echo-cancel module under test with `pw-cli load-module` and a `library.name` argument (`aec/libspa-aec-dtln` or `aec/libspa-aec-webrtc`) instead of `pactl load-module module-echo-cancel aec_method=...`, using node names `bench-source` and `bench-sink`; (c) record `bench-source` to `<name>.aec.wav` and play `far.wav` into `bench-sink` while injecting `near.wav` into `mixbus` after a 9 s lead-in; (d) unload everything on exit via a `trap`. The engine under test is chosen with `ENGINE=dtln|webrtc` and `AEC_ARGS='{ ... }'`.

- [ ] **Step 3: Write the scorer** `bench/score.py`

Copy `/tmp/claude-1000/s/440454659814/scratchpad/aec/exp/score.py` and `score2.py` into one file `bench/score.py` (they define `load`, `lag_of`, `logbands` and the band metrics used for every result in the design phase). Adapt it to: take the stimuli directory and one or more `*.aec.wav` files; locate `near.wav` inside each output by cross-correlation; and print for each file the band change (0.1-0.5, 0.5-1, 1-2, 2-4, 4-8 kHz), the distortion (mean absolute band change of active frames) and the pause leak.

- [ ] **Step 4: Run the benchmark and record the numbers**

```bash
bash bench/make_stimuli.sh
ENGINE=webrtc bash bench/trial.sh webrtc
ENGINE=dtln AEC_ARGS='{ dtln.model = 512 }' bash bench/trial.sh dtln512
ENGINE=dtln AEC_ARGS='{ dtln.model = 256 }' bash bench/trial.sh dtln256
python3 bench/score.py bench/stimuli webrtc.aec.wav dtln512.aec.wav dtln256.aec.wav
```
Expected: DTLN keeps the 1-4 kHz bands within about 1-3 dB of the original in the overlap while WebRTC loses about 10 dB or more at the same speaker level. If the numbers do not show that, stop and investigate before writing the README claims.

- [ ] **Step 5: Write `bench/README.md` and `README.md`**

`README.md` must contain, with the measured numbers from Step 4 filled in: what the plugin is, a config snippet, install steps (build, `meson install`, model conversion), the config key table from the Global Constraints, the CPU cost (about 5% of one core for 256 and 14% for 512 on a Ryzen AI 7 PRO 360, single thread, per the design-phase measurement), the licence note about the model weights, and a short "How it was validated" section pointing at `bench/`. Config snippet:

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

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "Add double-talk benchmark and README

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
```

---

### Task 10: Packaging, CI and licence outreach

**Files:**
- Create: `packaging/arch/PKGBUILD`, `.github/workflows/ci.yml`, `docs/licence-question.md`

**Interfaces:**
- Consumes: the meson project (options `engine`, `plugin`), `tools/convert_models.py`.
- Produces: a buildable Arch package definition; CI running the unit tests that need no models; a drafted (not sent) question for the DTLN-aec author.

- [ ] **Step 1: Write CI** `.github/workflows/ci.yml`

```yaml
name: ci
on: [push, pull_request]
jobs:
  unit:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: sudo apt-get update && sudo apt-get install -y meson ninja-build g++
      - run: meson setup build -Dengine=disabled -Dplugin=disabled
      - run: ninja -C build
      - run: meson test -C build --print-errorlogs
```
(The unit tests that need ONNX Runtime or models are skipped in CI; they run locally.)

- [ ] **Step 2: Write the PKGBUILD** `packaging/arch/PKGBUILD`

```bash
# Maintainer: Caio Quirino
pkgname=spa-aec-dtln-git
pkgver=0.1.0
pkgrel=1
pkgdesc='DTLN-aec neural echo-cancel backend for PipeWire (module-echo-cancel)'
arch=('x86_64' 'aarch64')
url='https://github.com/caioquirino/spa-aec-dtln'
license=('MIT')
depends=('pipewire' 'onnxruntime')
makedepends=('meson' 'git' 'uv')
source=("git+$url.git")
sha256sums=('SKIP')

# NOTE: the DTLN-aec weights have no separately stated licence (see docs/licence-question.md).
# This package converts the upstream models locally at build time and is not meant for the AUR
# until the upstream author has answered.

pkgver() {
  cd spa-aec-dtln
  printf '0.1.0.r%s.g%s' "$(git rev-list --count HEAD)" "$(git rev-parse --short HEAD)"
}

prepare() {
  cd spa-aec-dtln
  uv venv --python 3.12 .venv-convert
  uv pip install --python .venv-convert/bin/python -r tools/requirements-convert.txt
  .venv-convert/bin/python tools/convert_models.py
}

build() {
  arch-meson spa-aec-dtln build
  meson compile -C build
}

check() {
  meson test -C build --print-errorlogs
}

package() {
  meson install -C build --destdir "$pkgdir"
  install -Dm644 spa-aec-dtln/LICENSE "$pkgdir/usr/share/licenses/$pkgname/LICENSE"
}
```

- [ ] **Step 3: Draft the licence question** `docs/licence-question.md`

```markdown
# Question for the DTLN-aec author (draft, not yet sent)

Repository: https://github.com/breizhn/DTLN-aec

Hello, and thank you for DTLN-aec. I am building an open-source PipeWire echo-cancellation
plugin (MIT) that runs your pretrained models through ONNX Runtime, converted from the TFLite
files in `pretrained_models/`.

The README says "This code is licensed under the terms of the MIT license". Does that also
cover the pretrained model weights, and may converted copies (ONNX) be redistributed in a
package under the same terms? If you want attribution or a specific notice, please say how.
```

- [ ] **Step 4: Verify the package builds locally**

Run: `cd packaging/arch && makepkg -f --nodeps` (uses the local git checkout; skip `--nodeps` if all makedepends are installed)
Expected: a package `spa-aec-dtln-git-*.pkg.tar.zst` containing `usr/lib/spa-0.2/aec/libspa-aec-dtln.so` and `usr/share/spa-aec-dtln/models/*.onnx` (check with `bsdtar -tf`). Do not publish it.

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "Add CI, Arch packaging and the weights-licence question

Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>"
```

---

## Self-Review

**Spec coverage**

| Spec requirement | Task |
|---|---|
| SPA shim implementing `spa_audio_aec` | 2 (skeleton), 8 (real) |
| Engine: DTLN loop, ONNX, LSTM state | 6 |
| Rate converter + block-size FIFO | 3, 4 (`Fifo`), 7 |
| Delay aligner (GCC-PHAT, hold on unreliable) | 4, 7 |
| Config keys `dtln.model/threads/delay_ms/model_dir/provider` | 8 |
| Mono only, downmix, write all output channels | 8 (`impl_run`) |
| Real-time safety, overrun bypass + counter | 7 (bypass), 8 (counter logged at close) |
| Errors at `init` (model, rate, channels, delay hold) | 6, 8, 4 |
| Test layer 1 (resampler, STFT/FFT, delay) | 1, 3, 4 |
| Test layer 2 (golden vs TFLite) | 5, 6 |
| Test layer 3 (integration benchmark) | 9 |
| Models converted by script, not committed; licence open question | 5, 10 |
| Packaging (meson install, PKGBUILD) | 8 (install), 10 |
| Alignment spike | 2 |
| Order of work | Task order differs from the spec: the shim skeleton and probe moved to Task 2 so the alignment answer is known before the tracker is relied on. |

**Gap found and noted:** the spec lists the overrun counter as exposed in the plugin's info properties; this plan only logs it when the plugin closes (`impl_clear`). Exposing it through `spa_audio_aec_events.info` is deferred, since the interface for that is optional and the log line already makes overruns visible.

**Placeholders:** the only deliberately parameterised items are measured values to be filled in (Task 2 `docs/alignment.md`, Task 9 README numbers), and Task 9 steps 2-3 describe adapting existing harness files from the design phase instead of reproducing them in full; those scratch files live in `/tmp/claude-1000/s/440454659814/scratchpad/aec/exp/` and may be gone, in which case the described behaviour is the specification.

**Type consistency:** `HopProcessor::kHop` (128) is used by `DtlnEngine` and `AecProcessor`; `AecProcessor::process(const float*, const float*, float*, size_t)` is the call the shim makes; `PluginConfig` fields match the `parse_config` branches and the shim's use; `Resampler::process(const float*, size_t, std::vector<float>&)` is used identically in Tasks 3 and 7; `DelayTracker::push(mic, ref, n)` and `lag()` match Task 7's use; `Fifo::{push,pop,data,size}` match.
