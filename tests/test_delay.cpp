#include <algorithm>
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
