#pragma once

#include <stddef.h>

// Needed to link the CUDA DLL into the app: export while building the library,
// import from its callers. CMake sets CUDA_EXT_BUILD only for the library.
#if defined(_WIN32)
#if defined(CUDA_EXT_BUILD)
#define CUDA_EXT_API __declspec(dllexport)
#else
#define CUDA_EXT_API __declspec(dllimport)
#endif
#else
// The rest of the shared library is built with hidden symbols.
#define CUDA_EXT_API __attribute__((visibility("default")))
#endif

// Use C linker names across compilers. The macro keeps noexcept out of C code.
#ifdef __cplusplus
#define CUDA_EXT_NOEXCEPT noexcept
extern "C" {
#else
#define CUDA_EXT_NOEXCEPT
#endif
// This boundary carries C values only. C++ objects and exceptions must stay
// with the compiler and standard library that created them.
CUDA_EXT_API int cuda_add(int a, int b) CUDA_EXT_NOEXCEPT;

// Status codes match CUDA runtime errors; zero means success.
CUDA_EXT_API int cuda_device_count(int *count) CUDA_EXT_NOEXCEPT;
CUDA_EXT_API const char *cuda_error_string(int status) CUDA_EXT_NOEXCEPT;

// Copy count contiguous host floats from each input to the GPU and return their
// dot product in output. Waits for completion; output changes only on success.
// Empty inputs may be null and produce zero.
CUDA_EXT_API int cuda_dot_f32(const float *left, const float *right,
                              size_t count, float *output) CUDA_EXT_NOEXCEPT;
#ifdef __cplusplus
}
#endif

#undef CUDA_EXT_API
#undef CUDA_EXT_NOEXCEPT
