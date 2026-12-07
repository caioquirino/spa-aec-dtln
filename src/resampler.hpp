#pragma once
#include <cstddef>
#include <vector>

namespace dtln {

// Streaming rational polyphase resampler: Kaiser-windowed sinc (beta 9, ~90 dB stopband).
class Resampler {
 public:
  Resampler(unsigned in_rate, unsigned out_rate);
  // Appends n_in input samples and writes every newly available output sample to `out`
  // (cleared first).
  void process(const float* in, size_t n_in, std::vector<float>& out);
  double latency_seconds() const;

 private:
  unsigned L_, M_, in_rate_;
  std::vector<float> h_;     // taps at the upsampled rate, gain L
  std::vector<float> hist_;  // input history
  long long base_ = 0;       // absolute input index of hist_[0]
  long long total_in_ = 0;   // inputs received
  long long next_m_ = 0;     // next output index
};

}  // namespace dtln
