// Passthrough SPA AEC plugin with a debug probe. Replaced by the real shim in Task 8.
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
#include <cstdio>
#include <cstring>
#include <new>
#include <string>
#include <vector>

namespace {

struct State {
  std::string probe_dir;
  FILE* probe_rec = nullptr;
  FILE* probe_play = nullptr;
  uint32_t rate = 48000, rec_ch = 1, play_ch = 1, out_ch = 1;
  uint64_t probed = 0;
  std::vector<float> mono_rec, mono_play;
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

int impl_init2(void* object, const struct spa_dict* args, struct spa_audio_info_raw* play,
               struct spa_audio_info_raw* rec, struct spa_audio_info_raw* out) {
  auto* self = static_cast<Impl*>(object);
  State& st = *self->st;
  if (args) {
    const struct spa_dict_item* it;
    spa_dict_for_each(it, args) {
      if (spa_streq(it->key, "dtln.probe_dir")) st.probe_dir = it->value;
    }
  }
  st.rate = rec->rate ? rec->rate : 48000;
  st.rec_ch = rec->channels ? rec->channels : 1;
  st.play_ch = play->channels ? play->channels : 1;
  st.out_ch = out->channels ? out->channels : st.rec_ch;
  st.mono_rec.assign(4096, 0.f);
  st.mono_play.assign(4096, 0.f);
  if (!st.probe_dir.empty()) {
    st.probe_rec = std::fopen((st.probe_dir + "/rec.f32").c_str(), "wb");
    st.probe_play = std::fopen((st.probe_dir + "/play.f32").c_str(), "wb");
    if (FILE* f = std::fopen((st.probe_dir + "/info.txt").c_str(), "w")) {
      std::fprintf(f, "rate=%u rec_ch=%u play_ch=%u out_ch=%u\n", st.rate, st.rec_ch, st.play_ch,
                   st.out_ch);
      std::fclose(f);
    }
  }
  spa_log_info(self->log, "spa-aec-dtln: init rate=%u rec=%u play=%u out=%u", st.rate, st.rec_ch,
               st.play_ch, st.out_ch);
  return 0;
}

int impl_init(void* object, const struct spa_dict* args, const struct spa_audio_info_raw* info) {
  struct spa_audio_info_raw a = *info, b = *info, c = *info;
  return impl_init2(object, args, &a, &b, &c);
}

int impl_run(void* object, const float* rec[], const float* play[], float* out[], uint32_t n) {
  auto* self = static_cast<Impl*>(object);
  State& st = *self->st;
  if (st.probe_rec && st.probed < uint64_t(st.rate) * 20) {
    for (uint32_t off = 0; off < n; off += 4096) {
      const uint32_t m = std::min<uint32_t>(4096, n - off);
      for (uint32_t i = 0; i < m; ++i) {
        float r = 0.f, p = 0.f;
        for (uint32_t c = 0; c < st.rec_ch; ++c) r += rec[c][off + i];
        for (uint32_t c = 0; c < st.play_ch; ++c) p += play[c][off + i];
        st.mono_rec[i] = r / float(st.rec_ch);
        st.mono_play[i] = p / float(st.play_ch);
      }
      std::fwrite(st.mono_rec.data(), sizeof(float), m, st.probe_rec);
      std::fwrite(st.mono_play.data(), sizeof(float), m, st.probe_play);
    }
    st.probed += n;
  }
  for (uint32_t c = 0; c < st.out_ch; ++c)
    std::memcpy(out[c], rec[c < st.rec_ch ? c : 0], n * sizeof(float));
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
    if (self->st->probe_rec) std::fclose(self->st->probe_rec);
    if (self->st->probe_play) std::fclose(self->st->probe_play);
    delete self->st;
    self->st = nullptr;
  }
  return 0;
}

size_t impl_get_size(const struct spa_handle_factory*, const struct spa_dict*) {
  return sizeof(Impl);
}

int impl_init_handle(const struct spa_handle_factory*, struct spa_handle* handle,
                     const struct spa_dict*, const struct spa_support* support,
                     uint32_t n_support) {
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
  self->aec.latency = "1024/48000";
  self->st = new (std::nothrow) State();
  return self->st ? 0 : -ENOMEM;
}

const struct spa_interface_info impl_interfaces[] = {
    {SPA_TYPE_INTERFACE_AUDIO_AEC},
};

int impl_enum_interface_info(const struct spa_handle_factory*, const struct spa_interface_info** info,
                             uint32_t* index) {
  if (*index >= SPA_N_ELEMENTS(impl_interfaces)) return 0;
  *info = &impl_interfaces[(*index)++];
  return 1;
}

const struct spa_handle_factory impl_factory = {
    SPA_VERSION_HANDLE_FACTORY, "spa.aec.dtln", nullptr, impl_get_size,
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
