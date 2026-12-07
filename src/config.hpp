#pragma once
#include <string>
#include <utility>
#include <vector>

namespace dtln {

struct PluginConfig {
  int model = 512;
  int threads = 1;
  int delay_ms = -1;  // -1 = estimate automatically
  std::string model_dir = "/usr/share/spa-aec-dtln/models";
  std::string provider = "cpu";
};

bool parse_config(const std::vector<std::pair<std::string, std::string>>& kv, PluginConfig& out,
                  std::string& err);

}  // namespace dtln
