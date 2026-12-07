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

// Uses the reference: output = mic - 0.5 * ref.
struct RefHop : dtln::HopProcessor {
  void process_hop(const float* mic, const float* ref, float* out) override {
    for (size_t i = 0; i < kHop; ++i) out[i] = mic[i] - 0.5f * ref[i];
  }
};

// Timing must never influence results in determinism tests.
dtln::AecProcessor::Options no_bypass() {
  dtln::AecProcessor::Options o;
  o.overrun_budget_ms = 0.0;
  return o;
}

std::vector<float> noise(size_t n, unsigned seed, float amp = 0.3f) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d(0.f, amp);
  std::vector<float> x(n);
  for (auto& v : x) v = d(rng);
  return x;
}

std::vector<float> run_chunked(unsigned rate, const std::vector<float>& mic,
                               const std::vector<float>& ref, size_t chunk0, bool use_ref = false) {
  std::unique_ptr<dtln::HopProcessor> h;
  if (use_ref) h = std::make_unique<RefHop>(); else h = std::make_unique<IdentityHop>();
  dtln::AecProcessor p(rate, std::move(h), no_bypass());
  std::vector<float> out(mic.size());
  size_t pos = 0, chunk = chunk0;
  while (pos < mic.size()) {
    size_t n = std::min(chunk, mic.size() - pos);
    p.process(mic.data() + pos, ref.data() + pos, out.data() + pos, n);
    pos += n;
    if (chunk0 != 480 && chunk0 != 10000) chunk = chunk * 7 % 1500 + 1;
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

  // 1b. Echo with a real delay (tracker locks mid-run), hop uses ref, includes a 10000 chunk.
  {
    const size_t n = rate * 5;
    auto ref = noise(n, 11);
    auto mic = noise(n, 12, 0.02f);
    for (size_t i = 2400; i < n; ++i) mic[i] += ref[i - 2400];
    auto a = run_chunked(rate, mic, ref, 1024, true);
    auto b = run_chunked(rate, mic, ref, 1, true);
    auto c = run_chunked(rate, mic, ref, 333, true);
    auto d = run_chunked(rate, mic, ref, 480, true);
    auto e = run_chunked(rate, mic, ref, 10000, true);
    for (size_t i = 0; i < a.size(); ++i) {
      CHECK(a[i] == b[i]);
      CHECK(a[i] == c[i]);
      CHECK(a[i] == d[i]);
      CHECK(a[i] == e[i]);
    }
  }

  // 1c. Other graph rates: invariance and no steady-state underruns with 10 ms callbacks.
  for (unsigned r : {44100u, 8000u, 192000u}) {
    const size_t n = size_t(r) * 4;
    auto mic = noise(n, 21), ref = noise(n, 22);
    auto a = run_chunked(r, mic, ref, 1024, true);
    auto b = run_chunked(r, mic, ref, 333, true);
    for (size_t i = 0; i < a.size(); ++i) CHECK(a[i] == b[i]);
    dtln::AecProcessor p(r, std::make_unique<IdentityHop>(), no_bypass());
    std::vector<float> out(n);
    const size_t cb = r / 100;
    for (size_t pos = 0; pos + cb <= n; pos += cb) p.process(&mic[pos], &ref[pos], &out[pos], cb);
    CHECK(p.underruns() == 0);
  }

  // 2. A 1 kHz tone passes through with unity gain once the pipeline is primed, and the
  //    steady state never underruns with 10 ms callbacks.
  {
    std::vector<float> mic(rate * 2), ref(rate * 2, 0.f), out(rate * 2);
    for (size_t i = 0; i < mic.size(); ++i)
      mic[i] = float(0.5 * std::sin(2.0 * M_PI * 1000.0 * double(i) / rate));
    dtln::AecProcessor p(rate, std::make_unique<IdentityHop>(), no_bypass());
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
