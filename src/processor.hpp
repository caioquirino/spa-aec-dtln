#pragma once
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

#include "delay.hpp"
#include "fifo.hpp"
#include "hop_processor.hpp"
#include "resampler.hpp"

namespace dtln {

// Mono echo canceller front end: graph rate <-> 16 kHz, delay alignment, hop scheduling and
// overrun bypass around a HopProcessor.
class AecProcessor {
 public:
  struct Options {
    int fixed_delay_ms = -1;  // -1: estimate automatically
    int max_delay_ms = 200;
    // Bypass hops once inference time debt exceeds this many ms; <= 0 disables the bypass.
    double overrun_budget_ms = 16.0;
  };
  AecProcessor(unsigned rate, std::unique_ptr<HopProcessor> hop, const Options& opt);
  void process(const float* mic, const float* ref, float* out, size_t n);
  uint64_t overruns() const { return overruns_; }
  uint64_t underruns() const { return underruns_; }
  int delay_samples16k() const;

 private:
  void process_chunk(const float* mic, const float* ref, float* out, size_t n);

  std::unique_ptr<HopProcessor> hop_;
  double overrun_budget_ms_;
  size_t max_delay_samples_;
  Resampler down_mic_, down_ref_, up_;
  DelayTracker tracker_;
  RefDelay ref_delay_, mic_pass_;
  Fifo mic16_, ref16_, out16_, out_fifo_;
  std::vector<float> tmp_a_, tmp_b_, tmp_c_;
  std::vector<float> aligned_, passthru_, hop_out_;
  double debt_ms_ = 0.0;
  uint64_t overruns_ = 0, underruns_ = 0;
  int fixed_delay_samples_ = -1;
};

}  // namespace dtln
