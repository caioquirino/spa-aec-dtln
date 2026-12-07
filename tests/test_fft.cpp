#include <cmath>
#include <random>
#include <stdexcept>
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
