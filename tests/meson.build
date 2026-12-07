unit_tests = ['fft', 'resampler', 'delay']

foreach t : unit_tests
  exe = executable('test_' + t, 'test_' + t + '.cpp',
    include_directories: inc, dependencies: core_dep)
  test(t, exe)
endforeach
