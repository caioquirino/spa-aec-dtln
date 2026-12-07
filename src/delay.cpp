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
