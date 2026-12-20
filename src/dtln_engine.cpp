#include "dtln_engine.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "fft.hpp"

namespace dtln {
namespace {

constexpr size_t kBlock = 512, kBins = kBlock / 2 + 1, kHop = HopProcessor::kHop;

// One DTLN-aec model half. Inputs are bound by rank, not position: the rank-4 input is the
// LSTM state; the other two are, in the model's own order, [signal, loopback]. Outputs are
// [result, new state]. All tensors alias buffers owned here, so running allocates nothing.
struct Half {
  std::unique_ptr<Ort::Session> session;
  std::string sig_name, state_name, lpb_name, res_name, new_state_name;
  std::vector<float> state, new_state;
  Ort::Value sig_val{nullptr}, lpb_val{nullptr}, res_val{nullptr};
  Ort::Value state_val{nullptr}, new_state_val{nullptr};
  const char* in_names[3] = {};
  const char* out_names[2] = {};
  const OrtValue* in_vals[3] = {};
  OrtValue* out_vals[2] = {};
};

}  // namespace

struct DtlnEngine::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "spa-aec-dtln"};
  Ort::SessionOptions opts;
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Fft fft{kBlock};
  Half h1, h2;
  std::array<float, kBlock> in_buf{}, lpb_buf{}, out_buf{}, est{}, res2{};
  std::array<float, kBins> mag{}, lpb_mag{}, mask{};
  std::array<cf, kBins> spec{}, lpb_spec{};

  static void fail(const std::string& what, const std::string& path) {
    throw std::runtime_error("spa-aec-dtln: " + what + " " + path);
  }

  // Load a model and bind its tensors to the given buffers (each `elems` long, shape [1,1,n]).
  void load(Half& h, const std::string& path, float* sig, float* lpb, float* res, size_t n_sig,
            size_t n_res) {
    if (!std::ifstream(path)) fail("cannot open model file", path);
    try {
      h.session = std::make_unique<Ort::Session>(env, path.c_str(), opts);
    } catch (const Ort::Exception& e) {
      fail(std::string("cannot load model (") + e.what() + "):", path);
    }
    Ort::AllocatorWithDefaultOptions alloc;
    std::vector<std::string> others;
    std::vector<int64_t> st_shape;
    for (size_t i = 0; i < h.session->GetInputCount(); ++i) {
      std::string name = h.session->GetInputNameAllocated(i, alloc).get();
      auto shape = h.session->GetInputTypeInfo(i).GetTensorTypeAndShapeInfo().GetShape();
      if (shape.size() == 4) {
        if (!st_shape.empty()) fail("more than one state input in model", path);
        h.state_name = name;
        st_shape = shape;
      } else {
        others.push_back(name);
      }
    }
    if (others.size() != 2 || st_shape.empty()) fail("unexpected inputs in model", path);
    if (h.session->GetOutputCount() != 2) fail("unexpected outputs in model", path);
    h.sig_name = others[0];
    h.lpb_name = others[1];
    h.res_name = h.session->GetOutputNameAllocated(0, alloc).get();
    h.new_state_name = h.session->GetOutputNameAllocated(1, alloc).get();

    size_t state_elems = 1;
    for (auto& d : st_shape) {
      if (d <= 0) fail("dynamic state shape in model", path);
      state_elems *= size_t(d);
    }
    h.state.assign(state_elems, 0.f);
    h.new_state.assign(state_elems, 0.f);

    const std::array<int64_t, 3> in_shape{1, 1, int64_t(n_sig)}, out_shape{1, 1, int64_t(n_res)};
    h.sig_val = Ort::Value::CreateTensor<float>(mem, sig, n_sig, in_shape.data(), 3);
    h.lpb_val = Ort::Value::CreateTensor<float>(mem, lpb, n_sig, in_shape.data(), 3);
    h.res_val = Ort::Value::CreateTensor<float>(mem, res, n_res, out_shape.data(), 3);
    h.state_val = Ort::Value::CreateTensor<float>(mem, h.state.data(), state_elems,
                                                  st_shape.data(), st_shape.size());
    h.new_state_val = Ort::Value::CreateTensor<float>(mem, h.new_state.data(), state_elems,
                                                      st_shape.data(), st_shape.size());
    h.in_names[0] = h.sig_name.c_str();
    h.in_names[1] = h.state_name.c_str();
    h.in_names[2] = h.lpb_name.c_str();
    h.out_names[0] = h.res_name.c_str();
    h.out_names[1] = h.new_state_name.c_str();
    h.in_vals[0] = h.sig_val;
    h.in_vals[1] = h.state_val;
    h.in_vals[2] = h.lpb_val;
    h.out_vals[0] = h.res_val;
    h.out_vals[1] = h.new_state_val;
  }

  // Never throws. Returns false if ORT reported an error.
  bool run(Half& h) {
    const OrtApi& api = Ort::GetApi();
    OrtStatus* st = api.Run(*h.session, nullptr, h.in_names, h.in_vals, 3, h.out_names, 2,
                            h.out_vals);
    if (st) {
      api.ReleaseStatus(st);
      return false;
    }
    std::memcpy(h.state.data(), h.new_state.data(), h.state.size() * sizeof(float));
    return true;
  }

  void clear_states() {
    for (Half* h : {&h1, &h2}) {
      std::fill(h->state.begin(), h->state.end(), 0.f);
      std::fill(h->new_state.begin(), h->new_state.end(), 0.f);
    }
    out_buf.fill(0.f);
  }

  uint64_t errors = 0;
  std::string provider_used = "cpu";

  // Append one execution provider to `opts`. "cpu" is ONNX Runtime's built-in default.
  void append_provider(const std::string& name, int device_id) {
    try {
      if (name == "cpu") return;
      if (name == "cuda") {
        Ort::CUDAProviderOptions o;
        o.Update({{"device_id", std::to_string(device_id)}});
        opts.AppendExecutionProvider_CUDA_V2(*o);
      } else if (name == "tensorrt") {
        Ort::TensorRTProviderOptions o;
        o.Update({{"device_id", std::to_string(device_id)}});
        opts.AppendExecutionProvider_TensorRT_V2(*o);
      } else if (name == "openvino") {
        opts.AppendExecutionProvider("OpenVINO", {{"device_type", "GPU"}});
      } else {
        throw std::runtime_error("unknown provider");
      }
    } catch (const std::exception& e) {
      throw std::runtime_error("spa-aec-dtln: execution provider '" + name +
                               "' is not available (" + e.what() + ")");
    }
  }

  // (Re)build the sessions for one provider.
  void setup(const DtlnEngine::Config& cfg, const std::string& provider) {
    opts = Ort::SessionOptions();
    opts.SetIntraOpNumThreads(std::max(1, cfg.threads));
    opts.SetInterOpNumThreads(1);
    opts.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    opts.AddConfigEntry("session.intra_op.allow_spinning", "0");
    append_provider(provider, cfg.device_id);
    const std::string base = cfg.model_dir + "/dtln_aec_" + std::to_string(cfg.model_size);
    load(h1, base + "_1.onnx", mag.data(), lpb_mag.data(), mask.data(), kBins, kBins);
    load(h2, base + "_2.onnx", est.data(), lpb_buf.data(), res2.data(), kBlock, kBlock);
    provider_used = provider;
  }
};

static const DtlnEngine::Config& validated(const DtlnEngine::Config& cfg) {
  if (cfg.model_size != 128 && cfg.model_size != 256 && cfg.model_size != 512)
    throw std::runtime_error("spa-aec-dtln: model size must be 128, 256 or 512");
  return cfg;
}

DtlnEngine::DtlnEngine(const Config& cfg) : p_((validated(cfg), std::make_unique<Impl>())) {
  const std::vector<std::string> chain =
      cfg.provider == "auto" ? std::vector<std::string>{"cuda", "cpu"}
                             : std::vector<std::string>{cfg.provider};
  for (size_t i = 0; i < chain.size(); ++i) {
    try {
      p_->setup(cfg, chain[i]);
      return;
    } catch (const std::exception&) {
      if (i + 1 == chain.size()) throw;  // out of candidates: report the last failure
    }
  }
}

DtlnEngine::~DtlnEngine() = default;

void DtlnEngine::reset() {
  p_->clear_states();
  p_->in_buf.fill(0.f);
  p_->lpb_buf.fill(0.f);
}

uint64_t DtlnEngine::errors() const { return p_->errors; }

const std::string& DtlnEngine::provider() const { return p_->provider_used; }

void DtlnEngine::process_hop(const float* mic, const float* ref, float* out) {
  Impl& p = *p_;
  // Shift the analysis windows and append the new hop.
  std::memmove(p.in_buf.data(), p.in_buf.data() + kHop, (kBlock - kHop) * sizeof(float));
  std::memcpy(p.in_buf.data() + (kBlock - kHop), mic, kHop * sizeof(float));
  std::memmove(p.lpb_buf.data(), p.lpb_buf.data() + kHop, (kBlock - kHop) * sizeof(float));
  std::memcpy(p.lpb_buf.data() + (kBlock - kHop), ref, kHop * sizeof(float));

  // Part 1: magnitude spectra in, mask out.
  p.fft.rfft(p.in_buf.data(), p.spec.data());
  p.fft.rfft(p.lpb_buf.data(), p.lpb_spec.data());
  for (size_t k = 0; k < kBins; ++k) {
    p.mag[k] = std::abs(p.spec[k]);
    p.lpb_mag[k] = std::abs(p.lpb_spec[k]);
  }
  // If ORT fails, this hop is silent (zeros), the error counter is bumped and the LSTM states
  // and overlap buffer are cleared so the next hop starts from a consistent state. The input
  // windows keep sliding, so processing resumes by itself. process_hop never throws.
  if (!p.run(p.h1)) {
    p.errors++;
    p.clear_states();
    std::memset(out, 0, kHop * sizeof(float));
    return;
  }
  for (size_t k = 0; k < kBins; ++k) p.spec[k] *= p.mask[k];
  p.fft.irfft(p.spec.data(), p.est.data());

  // Part 2: masked time-domain block + loopback window in, enhanced block out; overlap-add.
  if (!p.run(p.h2)) {
    p.errors++;
    p.clear_states();
    std::memset(out, 0, kHop * sizeof(float));
    return;
  }
  std::memmove(p.out_buf.data(), p.out_buf.data() + kHop, (kBlock - kHop) * sizeof(float));
  std::memset(p.out_buf.data() + (kBlock - kHop), 0, kHop * sizeof(float));
  for (size_t i = 0; i < kBlock; ++i) p.out_buf[i] += p.res2[i];
  std::memcpy(out, p.out_buf.data(), kHop * sizeof(float));
}

}  // namespace dtln
