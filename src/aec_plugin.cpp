// SPA audio AEC plugin: DTLN-aec through ONNX Runtime. Mono processing; any channel layout is
// downmixed (rec, play) and the result is written to every output channel.
#include <spa/interfaces/audio/aec.h>
#include <spa/param/audio/raw.h>
#include <spa/support/log.h>
#include <spa/support/plugin.h>
#include <spa/utils/defs.h>
#include <spa/utils/dict.h>
#include <spa/utils/hook.h>
#include <spa/utils/names.h>
#include <spa/utils/string.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "config.hpp"
#include "dtln_engine.hpp"
#include "processor.hpp"

namespace {

constexpr uint32_t kScratch = 4096;

struct State {
  std::unique_ptr<dtln::AecProcessor> proc;
  uint32_t rate = 48000, rec_ch = 1, play_ch = 1, out_ch = 1;
  std::vector<float> mic, ref, out;
  uint64_t last_overruns = 0;
};

struct Impl {
  struct spa_handle handle;
  struct spa_audio_aec aec;
  struct spa_log* log;
  struct spa_hook_list hooks;
  State* st;
};

int impl_add_listener(void* object, struct spa_hook* listener,
                      const struct spa_audio_aec_events* events, void* data) {
  auto* self = static_cast<Impl*>(object);
  spa_hook_list_append(&self->hooks, listener, events, data);
  return 0;
}

int init2_body(void* object, const struct spa_dict* args, struct spa_audio_info_raw* rec,
               struct spa_audio_info_raw* out, struct spa_audio_info_raw* play) {
  auto* self = static_cast<Impl*>(object);
  State& st = *self->st;

  std::vector<std::pair<std::string, std::string>> kv;
  if (args) {
    const struct spa_dict_item* it;
    spa_dict_for_each(it, args) kv.emplace_back(it->key, it->value ? it->value : "");
  }
  dtln::PluginConfig cfg;
  std::string err;
  if (!dtln::parse_config(kv, cfg, err)) {
    spa_log_error(self->log, "spa-aec-dtln: %s", err.c_str());
    return -EINVAL;
  }
  dtln::Layout lay;
  if (!dtln::map_layout({rec->rate, rec->channels}, {out->rate, out->channels},
                        {play->rate, play->channels}, SPA_AUDIO_MAX_CHANNELS, lay, err)) {
    spa_log_error(self->log, "spa-aec-dtln: %s", err.c_str());
    return -EINVAL;
  }
  st.rate = lay.rate;
  st.rec_ch = lay.rec_ch;
  st.play_ch = lay.play_ch;
  st.out_ch = lay.out_ch;
  {
    const char* xdg = std::getenv("XDG_DATA_HOME");
    const char* home = std::getenv("HOME");
    std::string dir;
    if (!dtln::find_model_dir(cfg.model_dir, cfg.model, xdg ? xdg : "", home ? home : "",
                              DTLN_DEFAULT_MODEL_DIR, dir, err)) {
      spa_log_error(self->log, "spa-aec-dtln: %s", err.c_str());
      return -ENOENT;
    }
    cfg.model_dir = dir;
  }
  std::string provider_used;
  try {
    dtln::DtlnEngine::Config ec;
    ec.model_dir = cfg.model_dir;
    ec.model_size = cfg.model;
    ec.threads = cfg.threads;
    ec.provider = cfg.provider;
    ec.device_id = cfg.device_id;
    dtln::AecProcessor::Options po;
    po.fixed_delay_ms = cfg.delay_ms;
    auto engine = std::make_unique<dtln::DtlnEngine>(ec);
    provider_used = engine->provider();
    st.proc = std::make_unique<dtln::AecProcessor>(st.rate, std::move(engine), po);
  } catch (const std::bad_alloc&) {
    spa_log_error(self->log, "spa-aec-dtln: out of memory");
    return -ENOMEM;
  } catch (const std::exception& e) {
    spa_log_error(self->log, "%s (model dir: %s)", e.what(), cfg.model_dir.c_str());
    return -ENOENT;
  }
  st.mic.assign(kScratch, 0.f);
  st.ref.assign(kScratch, 0.f);
  st.out.assign(kScratch, 0.f);
  spa_log_info(self->log, "spa-aec-dtln: model %d on %s, rate %u, rec %u ch, play %u ch, out %u ch",
               cfg.model, provider_used.c_str(), st.rate, st.rec_ch, st.play_ch, st.out_ch);
  return 0;
}

// Nothing may throw across the C boundary.
int impl_init2(void* object, const struct spa_dict* args, struct spa_audio_info_raw* rec,
               struct spa_audio_info_raw* out, struct spa_audio_info_raw* play) {
  auto* self = static_cast<Impl*>(object);
  try {
    return init2_body(object, args, rec, out, play);
  } catch (const std::bad_alloc&) {
    spa_log_error(self->log, "spa-aec-dtln: out of memory");
    return -ENOMEM;
  } catch (const std::exception& e) {
    spa_log_error(self->log, "spa-aec-dtln: init failed: %s", e.what());
    return -EIO;
  } catch (...) {
    spa_log_error(self->log, "spa-aec-dtln: init failed (unknown exception)");
    return -EIO;
  }
}

int impl_init(void* object, const struct spa_dict* args, const struct spa_audio_info_raw* info) {
  struct spa_audio_info_raw a = *info, b = *info, c = *info;
  return impl_init2(object, args, &a, &b, &c);  // rec, out, play: all identical here
}

int impl_run(void* object, const float* rec[], const float* play[], float* out[], uint32_t n) {
  auto* self = static_cast<Impl*>(object);
  State& st = *self->st;
  if (!st.proc || !rec || !play || !out) return -EIO;  // channel counts are clamped by map_layout
  try {
  for (uint32_t off = 0; off < n; off += kScratch) {
    const uint32_t m = std::min(kScratch, n - off);
    for (uint32_t i = 0; i < m; ++i) {
      float r = 0.f, p = 0.f;
      for (uint32_t c = 0; c < st.rec_ch; ++c) r += rec[c][off + i];
      for (uint32_t c = 0; c < st.play_ch; ++c) p += play[c][off + i];
      st.mic[i] = r / float(st.rec_ch);
      st.ref[i] = p / float(st.play_ch);
    }
    st.proc->process(st.mic.data(), st.ref.data(), st.out.data(), m);
    for (uint32_t c = 0; c < st.out_ch; ++c) std::memcpy(out[c] + off, st.out.data(), m * sizeof(float));
  }
  } catch (...) {
    // Fail safe: pass the mic through untouched.
    for (uint32_t c = 0; c < st.out_ch; ++c) std::memcpy(out[c], rec[0], n * sizeof(float));
  }
  return 0;
}

int impl_set_props(void*, const struct spa_dict*) { return 0; }
int impl_activate(void*) { return 0; }
int impl_deactivate(void*) { return 0; }

const struct spa_audio_aec_methods impl_aec = {
    SPA_VERSION_AUDIO_AEC_METHODS,
    impl_add_listener,
    impl_init,
    impl_run,
    impl_set_props,
    impl_activate,
    impl_deactivate,
    nullptr,  // enum_props
    nullptr,  // get_params
    nullptr,  // set_params
    impl_init2,
};

int impl_get_interface(struct spa_handle* handle, const char* type, void** interface) {
  auto* self = reinterpret_cast<Impl*>(handle);
  if (spa_streq(type, SPA_TYPE_INTERFACE_AUDIO_AEC)) {
    *interface = &self->aec;
    return 0;
  }
  return -ENOENT;
}

int impl_clear(struct spa_handle* handle) {
  auto* self = reinterpret_cast<Impl*>(handle);
  if (self->st) {
    if (self->st->proc)
      spa_log_info(self->log, "spa-aec-dtln: closing, %llu overrun hops, %llu underrun samples",
                   (unsigned long long)self->st->proc->overruns(),
                   (unsigned long long)self->st->proc->underruns());
    delete self->st;
    self->st = nullptr;
  }
  spa_hook_list_clean(&self->hooks);
  return 0;
}

size_t impl_get_size(const struct spa_handle_factory*, const struct spa_dict*) { return sizeof(Impl); }

int impl_init_handle(const struct spa_handle_factory*, struct spa_handle* handle,
                     const struct spa_dict*, const struct spa_support* support, uint32_t n_support) {
  auto* self = reinterpret_cast<Impl*>(handle);
  self->handle.version = SPA_VERSION_HANDLE;
  self->handle.get_interface = impl_get_interface;
  self->handle.clear = impl_clear;
  self->log = static_cast<struct spa_log*>(spa_support_find(support, n_support, SPA_TYPE_INTERFACE_Log));
  spa_hook_list_init(&self->hooks);
  self->aec.iface = SPA_INTERFACE_INIT(SPA_TYPE_INTERFACE_AUDIO_AEC, SPA_VERSION_AUDIO_AEC,
                                       &impl_aec, self);
  self->aec.name = "dtln";
  self->aec.info = nullptr;
  // PipeWire's echo-cancel module treats this string as the processing block size (it overrides
  // node.latency and calls run() only on whole blocks), so we leave it unset: run() then gets
  // whatever block the graph uses (taken from the first buffer). AecProcessor primes 1024
  // samples at 48 kHz (~21 ms), enough for steady callbacks of up to that size; larger quanta
  // would show up as underruns in the closing log line.
  self->aec.latency = nullptr;
  self->st = new (std::nothrow) State();
  return self->st ? 0 : -ENOMEM;
}

const struct spa_interface_info impl_interfaces[] = {{SPA_TYPE_INTERFACE_AUDIO_AEC}};

int impl_enum_interface_info(const struct spa_handle_factory*, const struct spa_interface_info** info,
                             uint32_t* index) {
  if (*index >= SPA_N_ELEMENTS(impl_interfaces)) return 0;
  *info = &impl_interfaces[(*index)++];
  return 1;
}

const struct spa_handle_factory impl_factory = {
    SPA_VERSION_HANDLE_FACTORY, SPA_NAME_AEC, nullptr, impl_get_size,
    impl_init_handle,           impl_enum_interface_info,
};

}  // namespace

extern "C" SPA_EXPORT int spa_handle_factory_enum(const struct spa_handle_factory** factory,
                                                  uint32_t* index) {
  if (*index != 0) return 0;
  *factory = &impl_factory;
  (*index)++;
  return 1;
}
