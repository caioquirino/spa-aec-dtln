#include <string>
#include <utility>
#include <vector>

#include "check.hpp"
#include "config.hpp"

using KV = std::vector<std::pair<std::string, std::string>>;

int main() {
  std::string err;
  dtln::PluginConfig c;

  // Defaults.
  CHECK(dtln::parse_config({}, c, err));
  CHECK(c.model == 512 && c.threads == 1 && c.delay_ms == -1 && c.provider == "cpu");
  CHECK(!c.model_dir.empty());

  // Valid values.
  c = {};
  CHECK(dtln::parse_config({{"dtln.model", "256"}, {"dtln.threads", "2"}, {"dtln.delay_ms", "45"},
                            {"dtln.model_dir", "/x"}, {"dtln.provider", "cpu"}}, c, err));
  CHECK(c.model == 256 && c.threads == 2 && c.delay_ms == 45 && c.model_dir == "/x");

  // "auto" delay and foreign keys are accepted.
  c = {};
  CHECK(dtln::parse_config({{"dtln.delay_ms", "auto"}, {"webrtc.gain_control", "false"}}, c, err));
  CHECK(c.delay_ms == -1);

  // Rejections carry a message naming the key.
  for (const KV& bad : {KV{{"dtln.model", "300"}}, KV{{"dtln.threads", "0"}},
                        KV{{"dtln.delay_ms", "-5"}}, KV{{"dtln.delay_ms", "abc"}},
                        KV{{"dtln.provider", "rocm"}}, KV{{"dtln.nonsense", "1"}}}) {
    c = {};
    err.clear();
    CHECK(!dtln::parse_config(bad, c, err));
    CHECK(err.find(bad[0].first) != std::string::npos);
  }
  return 0;
}
