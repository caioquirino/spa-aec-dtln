#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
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
  CHECK(eng.errors() == 0);

  // 4. Smoke test: every model size constructs, binds and produces finite, non-silent output.
  for (int size : {128, 256, 512}) {
    if (!std::ifstream(std::string(md) + "/dtln_aec_" + std::to_string(size) + "_2.onnx")) continue;
    dtln::DtlnEngine::Config c;
    c.model_dir = md;
    c.model_size = size;
    dtln::DtlnEngine e(c);
    double energy = 0;
    float o[128];
    for (int h = 0; h < 100; ++h) {
      e.process_hop(&mic[h * 128], &ref[h * 128], o);
      for (float v : o) {
        CHECK(std::isfinite(v));
        energy += double(v) * v;
      }
    }
    std::fprintf(stderr, "size %d: output energy %g, errors %llu\n", size, energy,
                 (unsigned long long)e.errors());
    CHECK(energy > 0);
    CHECK(e.errors() == 0);
  }

  // 5. An invalid model size is rejected.
  {
    dtln::DtlnEngine::Config c;
    c.model_dir = md;
    c.model_size = 100;
    bool threw = false;
    try {
      dtln::DtlnEngine e(c);
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
  }
  return 0;
}
