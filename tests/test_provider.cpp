// Execution provider selection. Needs only the converted models (DTLN_MODEL_DIR); no golden data.
// DTLN_TEST_PROVIDERS="cuda tensorrt" additionally requires those providers to load and to agree
// with the CPU output. DTLN_BENCH=1 prints per-hop timing.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.hpp"
#include "dtln_engine.hpp"

namespace {
struct Run {
  std::vector<float> out;
  std::vector<double> hop_us;
  std::string provider;
};

Run run(const std::string& dir, const std::string& provider, const std::vector<float>& mic,
        const std::vector<float>& ref) {
  dtln::DtlnEngine::Config cfg;
  cfg.model_dir = dir;
  cfg.model_size = 512;
  cfg.provider = provider;
  dtln::DtlnEngine eng(cfg);
  Run r;
  r.provider = eng.provider();
  r.out.resize(mic.size());
  for (size_t i = 0; i < mic.size(); i += 128) {
    auto t0 = std::chrono::steady_clock::now();
    eng.process_hop(&mic[i], &ref[i], &r.out[i]);
    r.hop_us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
  }
  CHECK(eng.errors() == 0);
  return r;
}
}  // namespace

int main() {
  const char* md = std::getenv("DTLN_MODEL_DIR");
  if (!md || !*md) SKIP("DTLN_MODEL_DIR not set");
  const std::string dir = md;
  if (!std::ifstream(dir + "/dtln_aec_512_1.onnx")) SKIP("models not converted");

  // Unknown provider: construction throws and names it.
  {
    bool threw = false;
    try {
      run(dir, "nonsense", std::vector<float>(128), std::vector<float>(128));
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("nonsense") != std::string::npos;
    }
    CHECK(threw);
  }

  // 4 s of noise-like "mic" with a delayed, scaled copy of the "reference" mixed in.
  std::mt19937 rng(7);
  std::normal_distribution<float> n(0.f, 0.05f);
  const size_t len = 16000 * 4 / 128 * 128;
  std::vector<float> ref(len), mic(len);
  for (auto& x : ref) x = n(rng);
  for (size_t i = 0; i < len; ++i) mic[i] = 0.5f * (i >= 64 ? ref[i - 64] : 0.f) + 0.3f * n(rng);

  Run cpu = run(dir, "cpu", mic, ref);
  CHECK(cpu.provider == "cpu");

  // auto always yields a working engine, on whatever it picked.
  Run au = run(dir, "auto", mic, ref);
  CHECK(au.provider == "cpu" || au.provider == "cuda");

  std::vector<Run> others;
  if (const char* want = std::getenv("DTLN_TEST_PROVIDERS")) {
    std::istringstream is(want);
    for (std::string p; is >> p;) {
      Run r = run(dir, p, mic, ref);  // must not fall back: throws if unavailable
      CHECK(r.provider == p);
      double num = 0, den = 0;
      for (size_t i = 0; i < len; ++i) {
        num += double(r.out[i] - cpu.out[i]) * (r.out[i] - cpu.out[i]);
        den += double(cpu.out[i]) * cpu.out[i];
      }
      const double rel = std::sqrt(num / std::max(den, 1e-12));
      std::printf("%s vs cpu: relative RMS difference %.2e\n", p.c_str(), rel);
      CHECK(rel < 1e-3);
      others.push_back(std::move(r));
    }
  }

  if (std::getenv("DTLN_BENCH")) {
    auto report = [](const Run& r, const char* label) {
      std::vector<double> v(r.hop_us.begin() + 50, r.hop_us.end());  // skip warm-up
      std::sort(v.begin(), v.end());
      double sum = 0;
      for (double x : v) sum += x;
      std::printf("%-9s mean %7.1f us  p50 %7.1f  p99 %7.1f  max %8.1f  (budget 8000 us/hop)\n",
                  label, sum / double(v.size()), v[v.size() / 2], v[size_t(double(v.size()) * 0.99)],
                  v.back());
    };
    report(cpu, "cpu");
    for (auto& r : others) report(r, r.provider.c_str());
  }
  return 0;
}
