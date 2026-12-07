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

}  // namespace dtln
