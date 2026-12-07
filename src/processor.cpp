#include "processor.hpp"

#include <algorithm>
#include <cmath>

namespace dtln {
namespace {
constexpr unsigned kEngineRate = 16000;
constexpr size_t kMaxChunk = 4096;      // graph-rate samples handled per internal step
constexpr size_t kModelLatency = 384;   // DTLN output lags input by 384 samples @16 kHz
constexpr double kHopBudgetMs = 1000.0 * double(HopProcessor::kHop) / double(kEngineRate);
}  // namespace

AecProcessor::AecProcessor(unsigned rate, std::unique_ptr<HopProcessor> hop, const Options& opt)
    : hop_(std::move(hop)), overrun_budget_ms_(opt.overrun_budget_ms),
      max_delay_samples_(size_t(kEngineRate / 1000) * size_t(opt.max_delay_ms)), down_mic_(rate, kEngineRate),
      down_ref_(rate, kEngineRate), up_(kEngineRate, rate),
      tracker_(int(kEngineRate / 1000 * size_t(opt.max_delay_ms))),
      ref_delay_(size_t(kEngineRate / 1000 * size_t(opt.max_delay_ms))), mic_pass_(kModelLatency),
      mic16_(1 << 16), ref16_(1 << 16), out16_(1 << 16), out_fifo_(1 << 18),
      aligned_(HopProcessor::kHop), passthru_(HopProcessor::kHop), hop_out_(HopProcessor::kHop) {
  tmp_a_.reserve(1 << 16);
  tmp_b_.reserve(1 << 16);
  tmp_c_.reserve(1 << 16);
  if (opt.fixed_delay_ms >= 0)
    fixed_delay_samples_ = int(std::min(size_t(kEngineRate / 1000) * size_t(opt.fixed_delay_ms),
                                        max_delay_samples_));
  // Prime the output so a steady stream of callbacks never underruns.
  const size_t prime = size_t(std::llround(1024.0 * double(rate) / 48000.0));
  std::vector<float> zeros(prime, 0.f);
  out_fifo_.push(zeros.data(), zeros.size());
}

int AecProcessor::delay_samples16k() const {
  return fixed_delay_samples_ >= 0 ? fixed_delay_samples_ : tracker_.lag();
}

void AecProcessor::process(const float* mic, const float* ref, float* out, size_t n) {
  for (size_t off = 0; off < n; off += kMaxChunk)
    process_chunk(mic + off, ref + off, out + off, std::min(kMaxChunk, n - off));
}

void AecProcessor::process_chunk(const float* mic, const float* ref, float* out, size_t n) {
  down_mic_.process(mic, n, tmp_a_);
  down_ref_.process(ref, n, tmp_b_);
  mic16_.push(tmp_a_.data(), tmp_a_.size());
  ref16_.push(tmp_b_.data(), tmp_b_.size());

  const size_t hop = HopProcessor::kHop;
  while (mic16_.size() >= hop && ref16_.size() >= hop) {
    if (fixed_delay_samples_ < 0) tracker_.push(mic16_.data(), ref16_.data(), hop);
    const int lag = delay_samples16k();
    ref_delay_.process(ref16_.data(), aligned_.data(), hop, size_t(lag));
    // Keep the bypass path time-aligned with the model's own latency.
    mic_pass_.process(mic16_.data(), passthru_.data(), hop, kModelLatency);

    if (overrun_budget_ms_ > 0.0 && debt_ms_ > overrun_budget_ms_) {
      // Note: after bypassed hops the engine's windows/state are stale on recovery (accepted).
      // Falling behind real time: skip inference for this hop and give the debt time to drain.
      std::copy(passthru_.begin(), passthru_.end(), hop_out_.begin());
      debt_ms_ -= kHopBudgetMs;
      ++overruns_;
    } else {
      const auto t0 = std::chrono::steady_clock::now();
      hop_->process_hop(mic16_.data(), aligned_.data(), hop_out_.data());
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
      debt_ms_ = std::max(0.0, debt_ms_ + ms - kHopBudgetMs);
    }
    out16_.push(hop_out_.data(), hop);
    mic16_.pop(hop);
    ref16_.pop(hop);
  }

  up_.process(out16_.data(), out16_.size(), tmp_c_);
  out16_.pop(out16_.size());
  out_fifo_.push(tmp_c_.data(), tmp_c_.size());

  const size_t have = std::min(n, out_fifo_.size());
  std::copy(out_fifo_.data(), out_fifo_.data() + have, out);
  out_fifo_.pop(have);
  if (have < n) {
    std::fill(out + have, out + n, 0.f);
    underruns_ += n - have;
  }
}

}  // namespace dtln
