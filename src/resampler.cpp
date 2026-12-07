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
