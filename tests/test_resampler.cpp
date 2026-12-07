#include <algorithm>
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
  {
    dtln::Resampler r(48000, 16000);
    auto x = tone(1000, 48000, 48000);
    std::vector<float> y;
    r.process(x.data(), x.size(), y);
    CHECK(y.size() >= 15990 && y.size() <= 16010);
    CHECK_NEAR(rms(y, 1000, y.size() - 100), 0.5 / std::sqrt(2.0), 0.005);
  }
  {
    dtln::Resampler r(48000, 16000);
    auto x = tone(10000, 48000, 48000);
    std::vector<float> y;
    r.process(x.data(), x.size(), y);
    CHECK(rms(y, 1000, y.size() - 100) < 0.5 / std::sqrt(2.0) * 0.01);  // below -40 dB
  }
  {
    dtln::Resampler down(48000, 16000), up(16000, 48000);
    auto x = tone(2000, 48000, 96000);
    std::vector<float> a, b;
    down.process(x.data(), x.size(), a);
    up.process(a.data(), a.size(), b);
    CHECK(b.size() > 90000);
    CHECK_NEAR(rms(b, 4000, b.size() - 4000), 0.5 / std::sqrt(2.0), 0.01);
  }
  {
    dtln::Resampler r(44100, 16000);
    auto x = tone(1000, 44100, 44100);
    std::vector<float> y;
    r.process(x.data(), x.size(), y);
    CHECK(y.size() >= 15980 && y.size() <= 16020);
    CHECK_NEAR(rms(y, 1000, y.size() - 100), 0.5 / std::sqrt(2.0), 0.005);
  }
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
