#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>

#define CHECK(cond)                                                             \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                   \
  do {                                                                          \
    double _a = (a), _b = (b);                                                  \
    if (!(std::fabs(_a - _b) <= (tol))) {                                       \
      std::fprintf(stderr, "%s:%d: CHECK_NEAR failed: %s=%g vs %s=%g (tol %g)\n", \
                   __FILE__, __LINE__, #a, _a, #b, _b, double(tol));            \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

#define SKIP(msg)                                \
  do {                                           \
    std::fprintf(stderr, "SKIP: %s\n", msg);     \
    std::exit(77);                               \
  } while (0)
