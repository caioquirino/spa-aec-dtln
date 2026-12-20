#include <cstdio>
#include <cstdlib>
#include <string>
#include <unistd.h>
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
  CHECK(c.model_dir.empty());

  // Valid values.
  c = {};
  CHECK(dtln::parse_config({{"dtln.model", "256"}, {"dtln.threads", "2"}, {"dtln.delay_ms", "45"},
                            {"dtln.model_dir", "/x"}, {"dtln.provider", "cpu"}}, c, err));
  CHECK(c.model == 256 && c.threads == 2 && c.delay_ms == 45 && c.model_dir == "/x");

  // GPU providers and device id.
  for (const char* prov : {"auto", "cuda", "tensorrt", "openvino"}) {
    c = {};
    CHECK(dtln::parse_config({{"dtln.provider", prov}, {"dtln.device_id", "1"}}, c, err));
    CHECK(c.provider == prov && c.device_id == 1);
  }

  // "auto" delay and foreign keys are accepted.
  c = {};
  CHECK(dtln::parse_config({{"dtln.delay_ms", "auto"}, {"webrtc.gain_control", "false"}}, c, err));
  CHECK(c.delay_ms == -1);

  // Rejections carry a message naming the key.
  for (const KV& bad : {KV{{"dtln.model", "300"}}, KV{{"dtln.threads", "0"}},
                        KV{{"dtln.delay_ms", "-5"}}, KV{{"dtln.delay_ms", "abc"}},
                        KV{{"dtln.provider", "rocm"}}, KV{{"dtln.device_id", "-1"}}, KV{{"dtln.nonsense", "1"}}}) {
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

  // Model directory search, on a temp tree.
  char tmpl[] = "/tmp/dtln_cfg_XXXXXX";
  const std::string root = mkdtemp(tmpl);
  auto touch_models = [&](const std::string& d, const char* size, bool both) {
    std::system(("mkdir -p '" + d + "'").c_str());
    std::string b = d + "/dtln_aec_" + size;
    std::FILE* f = std::fopen((b + "_1.onnx").c_str(), "w");
    if (f) std::fclose(f);
    if (both && (f = std::fopen((b + "_2.onnx").c_str(), "w"))) std::fclose(f);
  };
  const std::string xdg = root + "/xdg", home = root + "/home", sys = root + "/sys";
  const std::string xdg_dir = xdg + "/spa-aec-dtln/models";
  const std::string home_dir = home + "/.local/share/spa-aec-dtln/models";
  std::string dir;
  // Nothing anywhere: error lists every directory and names the helper.
  CHECK(!dtln::find_model_dir("", 512, xdg, home, sys, dir, err));
  CHECK(err.find(xdg_dir) != std::string::npos && err.find(sys) != std::string::npos);
  CHECK(err.find("spa-aec-dtln-install-models") != std::string::npos);
  CHECK(err.find(home_dir) == std::string::npos);  // XDG_DATA_HOME wins over $HOME
  // Without XDG_DATA_HOME, ~/.local/share is used.
  CHECK(!dtln::find_model_dir("", 512, "", home, sys, dir, err));
  CHECK(err.find(home_dir) != std::string::npos);
  // A relative XDG_DATA_HOME is ignored in favour of $HOME/.local/share.
  CHECK(!dtln::find_model_dir("", 512, "relative/xdg", home, sys, dir, err));
  CHECK(err.find("relative/xdg") == std::string::npos && err.find(home_dir) != std::string::npos);
  // Only the system dir has the files.
  touch_models(sys, "512", true);
  CHECK(dtln::find_model_dir("", 512, xdg, home, sys, dir, err) && dir == sys);
  // A half-populated user dir is skipped.
  touch_models(xdg_dir, "512", false);
  CHECK(dtln::find_model_dir("", 512, xdg, home, sys, dir, err) && dir == sys);
  // A complete user dir wins; a different size is not satisfied by it.
  touch_models(xdg_dir, "512", true);
  CHECK(dtln::find_model_dir("", 512, xdg, home, sys, dir, err) && dir == xdg_dir);
  CHECK(!dtln::find_model_dir("", 256, xdg, home, sys, dir, err));
  // Explicit dir: used alone, never falls back.
  CHECK(dtln::find_model_dir(sys, 512, xdg, home, sys, dir, err) && dir == sys);
  const std::string empty = root + "/empty";
  touch_models(empty, "128", true);
  CHECK(!dtln::find_model_dir(empty, 512, xdg, home, sys, dir, err));
  CHECK(err.find(empty) != std::string::npos && err.find(xdg_dir) == std::string::npos);
  std::system(("rm -rf '" + root + "'").c_str());
  return 0;
}
