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
