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

bundled_ort = get_option('bundled_ort_dir')
bundled_ort_libdir = get_option('libdir') / 'spa-aec-dtln'
if bundled_ort != ''
  # Fallback for distros without a system ONNX Runtime: link an official prebuilt release
  # tarball (extracted, see docs/RELEASING.md) and install its shared library into a private
  # directory that the plugin finds through an RPATH.
  cxx = meson.get_compiler('cpp')
  ort_lib = cxx.find_library('onnxruntime', dirs: [bundled_ort / 'lib'], required: get_option('engine'))
  ort = declare_dependency(dependencies: ort_lib,
    include_directories: include_directories(bundled_ort / 'include', is_system: true))
else
  ort = dependency('libonnxruntime', required: get_option('engine'))
endif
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
    install_rpath: bundled_ort != '' ? get_option('prefix') / bundled_ort_libdir : '',
    link_args: ['-Wl,--exclude-libs,ALL'],
    install_dir: spa_plugindir / 'aec')
  if bundled_ort != ''
    # SONAME of the official tarball's library is libonnxruntime.so.1; install the real file under it.
    ort_real = run_command('sh', '-c', 'readlink -f "$1"', 'sh', bundled_ort / 'lib' / 'libonnxruntime.so',
      check: true).stdout().strip()
    install_data(ort_real, rename: ['libonnxruntime.so.1'], install_dir: bundled_ort_libdir)
    providers = bundled_ort / 'lib' / 'libonnxruntime_providers_shared.so'
    if fs.exists(providers)
      install_data(providers, install_dir: bundled_ort_libdir)
    endif
  endif
  # The converted DTLN-aec weights (see NOTICE) come from ./models, made by tools/convert_models.py.
  # -Dinstall_models=false builds and installs without them.
  if get_option('install_models')
    if not fs.is_dir('models')
      error('install_models=true needs a models/ directory (run tools/convert_models.py)')
    endif
    install_subdir('models', install_dir: get_option('datadir') / 'spa-aec-dtln',
      exclude_directories: ['tflite'])
  endif
endif

# Model helper, its converter and the docs install with the plugin; they carry no weights.
datadir_pkg = get_option('datadir') / 'spa-aec-dtln'
helper = configure_file(
  input: 'tools/spa-aec-dtln-install-models.in',
  output: 'spa-aec-dtln-install-models',
  configuration: {'DATADIR': get_option('prefix') / get_option('datadir')})
install_data(helper, install_dir: get_option('bindir'), install_mode: 'rwxr-xr-x')
# Reports a plugin/ONNX Runtime mismatch after a system ONNX Runtime upgrade (used by the Arch hook).
check_ort = configure_file(
  input: 'tools/spa-aec-dtln-check-ort.in',
  output: 'spa-aec-dtln-check-ort',
  configuration: {'PLUGIN': spa_plugindir / 'aec' / 'libspa-aec-dtln.so'})
install_data(check_ort, install_dir: get_option('bindir'), install_mode: 'rwxr-xr-x')
install_data('tools/convert_models.py', 'tools/requirements-convert.txt', 'tools/requirements-convert.lock', install_dir: datadir_pkg)
docdir_pkg = get_option('datadir') / 'doc' / 'spa-aec-dtln'
install_data('docs/examples/echo-cancel.conf', 'README.md', 'LICENSE', 'NOTICE', install_dir: docdir_pkg)
if bundled_ort != ''
  install_data(bundled_ort / 'LICENSE', bundled_ort / 'ThirdPartyNotices.txt',
    install_dir: docdir_pkg / 'onnxruntime')
endif
