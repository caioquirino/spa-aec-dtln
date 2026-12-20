unit_tests = ['fft', 'resampler', 'delay', 'processor', 'config']

foreach t : unit_tests
  exe = executable('test_' + t, 'test_' + t + '.cpp',
    include_directories: inc, dependencies: core_dep)
  test(t, exe)
endforeach

if ort.found()
  engine_test = executable('test_engine', 'test_engine.cpp', dependencies: engine_dep)
  test('engine', engine_test,
    env: {'DTLN_MODEL_DIR': get_option('test_model_dir'),
          'DTLN_GOLDEN_DIR': get_option('test_golden_dir')})
  provider_test = executable('test_provider', 'test_provider.cpp', dependencies: engine_dep)
  test('provider', provider_test,
    env: {'DTLN_MODEL_DIR': get_option('test_model_dir'),
          'DTLN_TEST_PROVIDERS': get_option('test_providers')})
endif
