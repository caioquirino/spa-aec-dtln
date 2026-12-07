#pragma once
#include <cstddef>
#include <vector>

#include "fft.hpp"

namespace dtln {

struct DelayResult {
  int lag = 0;            // samples; mic[t] ~ ref[t - lag]
  float confidence = 0.f; // peak / mean |correlation| in the search range
};

// GCC-PHAT delay estimation on two equally long windows of n samples (n power of two).
class GccPhat {
 public:
  explicit GccPhat(size_t n);
  DelayResult run(const float* mic, const float* ref, int max_lag);

 private:
  Fft fft_;
  std::vector<cf> x_, y_;
};

// out[t] = in[t - lag], lag clamped to max_lag.
class RefDelay {
 public:
  explicit RefDelay(size_t max_lag);
  void process(const float* in, float* out, size_t n, size_t lag);

 private:
  std::vector<float> ring_;
  size_t pos_ = 0;
};

// Rolling delay tracker. Re-estimates every `hop` samples on the last `window` samples.
class DelayTracker {
 public:
  DelayTracker(int max_lag, size_t window = 8192, size_t hop = 16000, float min_conf = 4.f);
  void push(const float* mic, const float* ref, size_t n);
  int lag() const { return lag_; }
  bool locked() const { return locked_; }

 private:
  void estimate();
  int max_lag_;
  size_t window_, hop_;
  float min_conf_;
  GccPhat gcc_;
  std::vector<float> mic_, ref_, m_, r_, hann_;
  size_t pos_ = 0, filled_ = 0, since_ = 0;
  int lag_ = 0, candidate_ = 0, agree_ = 0;
  bool locked_ = false;
};

}  // namespace dtln
