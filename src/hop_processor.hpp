#pragma once
#include <cstddef>

namespace dtln {

// Processes exactly kHop mono samples at 16 kHz: microphone + loudspeaker reference in,
// cleaned microphone out.
class HopProcessor {
 public:
  static constexpr size_t kHop = 128;
  virtual ~HopProcessor() = default;
  virtual void process_hop(const float* mic, const float* ref, float* out) = 0;
};

}  // namespace dtln
