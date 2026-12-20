#include "config.hpp"

#include <cerrno>
#include <cstdlib>
#include <fstream>

namespace dtln {
namespace {
bool to_int(const std::string& s, long& v) {
  if (s.empty()) return false;
  char* end = nullptr;
  errno = 0;
  v = std::strtol(s.c_str(), &end, 10);
  return errno == 0 && end && *end == '\0';
}
}  // namespace

bool parse_config(const std::vector<std::pair<std::string, std::string>>& kv, PluginConfig& out,
                  std::string& err) {
  for (const auto& [k, v] : kv) {
    long n = 0;
    if (k == "dtln.model") {
      if (!to_int(v, n) || (n != 128 && n != 256 && n != 512)) {
        err = "dtln.model must be 128, 256 or 512 (got '" + v + "')";
        return false;
      }
      out.model = int(n);
    } else if (k == "dtln.threads") {
      if (!to_int(v, n) || n < 1 || n > 64) {
        err = "dtln.threads must be an integer from 1 to 64 (got '" + v + "')";
        return false;
      }
      out.threads = int(n);
    } else if (k == "dtln.delay_ms") {
      if (v == "auto") {
        out.delay_ms = -1;
      } else if (to_int(v, n) && n >= 0 && n <= 1000) {
        out.delay_ms = int(n);
      } else {
        err = "dtln.delay_ms must be 'auto' or an integer from 0 to 1000 (got '" + v + "')";
        return false;
      }
    } else if (k == "dtln.model_dir") {
      out.model_dir = v;
    } else if (k == "dtln.provider") {
      if (v != "cpu" && v != "auto" && v != "cuda" && v != "tensorrt" && v != "openvino") {
        err = "dtln.provider must be cpu, auto, cuda, tensorrt or openvino (got '" + v + "')";
        return false;
      }
      out.provider = v;
    } else if (k == "dtln.device_id") {
      if (!to_int(v, n) || n < 0 || n > 63) {
        err = "dtln.device_id must be an integer from 0 to 63 (got '" + v + "')";
        return false;
      }
      out.device_id = int(n);
    } else if (k.rfind("dtln.", 0) == 0) {
      err = "unknown option " + k;
      return false;
    }
  }
  return true;
}

bool map_layout(const StreamFormat& rec, const StreamFormat& out, const StreamFormat& play,
                unsigned max_channels, Layout& l, std::string& err) {
  if (play.rate != rec.rate || (out.rate != 0 && out.rate != rec.rate)) {
    err = "mismatched sample rates (rec " + std::to_string(rec.rate) + ", out " +
          std::to_string(out.rate) + ", play " + std::to_string(play.rate) + ")";
    return false;
  }
  if (rec.rate < 8000 || rec.rate > 192000) {
    err = "unsupported sample rate " + std::to_string(rec.rate);
    return false;
  }
  l.rate = rec.rate;
  l.rec_ch = rec.channels ? rec.channels : 1;
  l.play_ch = play.channels ? play.channels : 1;
  l.out_ch = out.channels ? out.channels : l.rec_ch;
  if (l.rec_ch > max_channels || l.play_ch > max_channels || l.out_ch > max_channels) {
    err = "unsupported channel layout";
    return false;
  }
  return true;
}

}  // namespace dtln

namespace dtln {

bool find_model_dir(const std::string& explicit_dir, int model, const std::string& xdg_data_home,
                    const std::string& home, const std::string& default_dir, std::string& out,
                    std::string& err) {
  const std::string stem = "dtln_aec_" + std::to_string(model);
  auto complete = [&](const std::string& d) {
    return bool(std::ifstream(d + "/" + stem + "_1.onnx")) &&
           bool(std::ifstream(d + "/" + stem + "_2.onnx"));
  };
  if (!explicit_dir.empty()) {
    if (complete(explicit_dir)) {
      out = explicit_dir;
      return true;
    }
    err = "model files " + stem + "_1.onnx and " + stem + "_2.onnx not found in dtln.model_dir " +
          explicit_dir + " (run spa-aec-dtln-install-models to create them)";
    return false;
  }
  std::vector<std::string> dirs;
  // XDG Base Directory spec: a relative XDG_DATA_HOME is invalid and must be ignored.
  if (!xdg_data_home.empty() && xdg_data_home[0] == '/')
    dirs.push_back(xdg_data_home + "/spa-aec-dtln/models");
  else if (!home.empty())
    dirs.push_back(home + "/.local/share/spa-aec-dtln/models");
  if (!default_dir.empty()) dirs.push_back(default_dir);
  for (const auto& d : dirs) {
    if (complete(d)) {
      out = d;
      return true;
    }
  }
  err = "model files " + stem + "_1.onnx and " + stem + "_2.onnx not found; directories tried: ";
  for (size_t i = 0; i < dirs.size(); ++i) err += (i ? ", " : "") + dirs[i];
  if (dirs.empty()) err += "(none)";
  err += ". Run spa-aec-dtln-install-models to download and convert them";
  return false;
}

}  // namespace dtln
