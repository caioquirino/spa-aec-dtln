project('spa-aec-dtln', 'cpp',
  version: '0.1.0',
  license: 'MIT',
  meson_version: '>=1.0',
  default_options: ['cpp_std=c++17', 'warning_level=2', 'buildtype=release',
                    'b_ndebug=if-release'])

threads = dependency('threads')
inc = include_directories('src')

core_sources = files(
  'src/fft.cpp',
)
core = static_library('dtln_core', core_sources,
  include_directories: inc, dependencies: threads, pic: true)
core_dep = declare_dependency(link_with: core, include_directories: inc,
  dependencies: threads)

subdir('tests')
