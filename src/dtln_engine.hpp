#pragma once
#include <cstdint>
#include <memory>
#include <string>

#include "hop_processor.hpp"

#ifndef DTLN_DEFAULT_MODEL_DIR
#define DTLN_DEFAULT_MODEL_DIR "/usr/share/spa-aec-dtln/models"
#endif

namespace dtln {

// DTLN-aec through ONNX Runtime. Output lags input by 384 samples (24 ms).
class DtlnEngine : public HopProcessor {
 public:
  struct Config {
    std::string model_dir = DTLN_DEFAULT_MODEL_DIR;
    int model_size = 512;  // 128, 256 or 512
    int threads = 1;
    // Execution provider: "cpu", "cuda", "tensorrt", "openvino" or "auto" (CUDA if it loads,
    // else CPU). An explicit provider that cannot be set up throws; only "auto" falls back.
    std::string provider = "cpu";
    int device_id = 0;  // GPU index for cuda / tensorrt
  };
  explicit DtlnEngine(const Config& cfg);  // throws std::runtime_error
  ~DtlnEngine() override;
  void process_hop(const float* mic, const float* ref, float* out) override;
  void reset();
  // Number of hops whose ONNX Runtime call failed (those hops output silence).
  uint64_t errors() const;
  // The provider actually in use ("cpu", "cuda", ...); differs from the request only for "auto".
  const std::string& provider() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};

}  // namespace dtln
