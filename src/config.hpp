#pragma once
#include <string>
#include <utility>
#include <vector>

#ifndef DTLN_DEFAULT_MODEL_DIR
#define DTLN_DEFAULT_MODEL_DIR "/usr/share/spa-aec-dtln/models"
#endif

namespace dtln {

struct PluginConfig {
  int model = 512;
  int threads = 1;
  int delay_ms = -1;  // -1 = estimate automatically
  std::string model_dir;  // empty = search the standard locations (see find_model_dir)
  std::string provider = "cpu";  // cpu | cuda | tensorrt | openvino | auto
  int device_id = 0;             // GPU index for cuda / tensorrt
};

bool parse_config(const std::vector<std::pair<std::string, std::string>>& kv, PluginConfig& out,
                  std::string& err);

// Where the model files for `model` (128/256/512) live. A non-empty `explicit_dir` is used as is
// and nothing else is searched. Otherwise the candidates are, in order,
// <xdg_data_home>/spa-aec-dtln/models (or <home>/.local/share/spa-aec-dtln/models when
// xdg_data_home is empty or not an absolute path) and `default_dir`; the first holding both dtln_aec_<model>_1.onnx and
// _2.onnx wins. Returns false with `err` listing every directory tried. Meant to run at init only.
bool find_model_dir(const std::string& explicit_dir, int model, const std::string& xdg_data_home,
                    const std::string& home, const std::string& default_dir, std::string& out,
                    std::string& err);

// Channel/rate layout handed to init2. PipeWire's module-echo-cancel calls
// init2(args, &rec_info, &out_info, &play_info), i.e. the order is (rec, out, play), whatever the
// parameter names in spa/interfaces/audio/aec.h say (aec-webrtc.cpp follows the same order).
struct StreamFormat {
  unsigned rate = 0;
  unsigned channels = 0;
};
struct Layout {
  unsigned rate = 48000, rec_ch = 1, play_ch = 1, out_ch = 1;
};
// out.channels == 0 means "same as rec". Fails on mismatched rates, an unsupported rate or more than
// max_channels channels on any stream.
bool map_layout(const StreamFormat& rec, const StreamFormat& out, const StreamFormat& play,
                unsigned max_channels, Layout& l, std::string& err);

}  // namespace dtln
