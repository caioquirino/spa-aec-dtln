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
  std::string model_dir = DTLN_DEFAULT_MODEL_DIR;
  std::string provider = "cpu";
};

bool parse_config(const std::vector<std::pair<std::string, std::string>>& kv, PluginConfig& out,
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
