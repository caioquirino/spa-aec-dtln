project('spa-aec-dtln', 'cpp',
  version: '0.1.0',
  license: 'MIT',
  meson_version: '>=1.0',
  default_options: ['cpp_std=c++17', 'warning_level=2', 'buildtype=release',
                    'b_ndebug=if-release'])

threads = dependency('threads')
add_project_arguments(
  '-DDTLN_DEFAULT_MODEL_DIR="' + (get_option('prefix') / get_option('datadir') / 'spa-aec-dtln' / 'models') + '"',
  language: 'cpp')
inc = include_directories('src')

core_sources = files(
  'src/fft.cpp',
  'src/resampler.cpp',
  'src/delay.cpp',
  'src/config.cpp',
  'src/processor.cpp',
)
core = static_library('dtln_core', core_sources,
  include_directories: inc, dependencies: threads, pic: true, gnu_symbol_visibility: 'hidden')
core_dep = declare_dependency(link_with: core, include_directories: inc,
  dependencies: threads)

ort = dependency('libonnxruntime', required: get_option('engine'))
# The plugin needs the engine, so plugin=enabled implies ORT is mandatory.
if get_option('plugin').enabled() and not ort.found()
  error('plugin=enabled requires libonnxruntime')
endif
if ort.found()
  engine = static_library('dtln_engine', 'src/dtln_engine.cpp',
    include_directories: inc, dependencies: [ort, core_dep], pic: true,
    gnu_symbol_visibility: 'hidden')
  engine_dep = declare_dependency(link_with: engine, include_directories: inc,
    dependencies: [ort, core_dep])
endif

subdir('tests')

fs = import('fs')
spa = dependency('libspa-0.2', required: get_option('plugin'))
if spa.found() and ort.found()
  spa_plugindir = spa.get_variable(pkgconfig: 'plugindir',
    default_value: get_option('prefix') / get_option('libdir') / 'spa-0.2')
  shared_module('spa-aec-dtln', 'src/aec_plugin.cpp',
    name_prefix: 'lib',
    dependencies: [engine_dep, spa],
    gnu_symbol_visibility: 'hidden',
    install: true,
    link_args: ['-Wl,--exclude-libs,ALL'],
    install_dir: spa_plugindir / 'aec')
  if fs.is_dir('models')
    install_subdir('models', install_dir: get_option('datadir') / 'spa-aec-dtln',
      exclude_directories: ['tflite'])
  endif
endif
