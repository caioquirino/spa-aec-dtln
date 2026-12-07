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

  // Layout mapping: rec 1 ch, out 1 ch, play 2 ch must keep their own counts.
  dtln::Layout l;
  CHECK(dtln::map_layout({48000, 1}, {48000, 1}, {48000, 2}, 64, l, err));
  CHECK(l.rec_ch == 1 && l.out_ch == 1 && l.play_ch == 2 && l.rate == 48000);
  CHECK(dtln::map_layout({44100, 2}, {0, 0}, {44100, 6}, 64, l, err));
  CHECK(l.rec_ch == 2 && l.out_ch == 2 && l.play_ch == 6);
  CHECK(!dtln::map_layout({48000, 1}, {48000, 1}, {44100, 2}, 64, l, err));
  CHECK(!dtln::map_layout({48000, 1}, {48000, 1}, {48000, 65}, 64, l, err));
  CHECK(!dtln::map_layout({4000, 1}, {4000, 1}, {4000, 1}, 64, l, err));
  return 0;
}
