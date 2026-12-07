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
