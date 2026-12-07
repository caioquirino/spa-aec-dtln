#include "config.hpp"

#include <cerrno>
#include <cstdlib>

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
      if (v != "cpu") {
        err = "dtln.provider only supports 'cpu' in this version (got '" + v + "')";
        return false;
      }
      out.provider = v;
    } else if (k.rfind("dtln.", 0) == 0) {
      err = "unknown option " + k;
      return false;
    }
  }
  return true;
}

}  // namespace dtln
