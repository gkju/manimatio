#include "cuda_ext.h"
#include <cstdio>
#include <limits>
#include <vector>

int main() {
  float output = -1;
  float input = 2;
  if (cuda_dot_f32(nullptr, nullptr, 0, &output) != 0 || output != 0)
    return 1;
  if (cuda_dot_f32(nullptr, &input, 1, &output) == 0 || output != 0 ||
      cuda_dot_f32(&input, nullptr, 1, &output) == 0 || output != 0 ||
      cuda_dot_f32(&input, &input, 1, nullptr) == 0 ||
      cuda_dot_f32(&input, &input, std::numeric_limits<size_t>::max(),
                   &output) == 0 ||
      output != 0)
    return 2;

  int device_count = 0;
  const auto device_status = cuda_device_count(&device_count);
  if (device_status != 0 || device_count == 0) {
    std::printf("CUDA unavailable: %s\n",
                device_status ? cuda_error_string(device_status) : "no device");
    return 77;
  }

  // Exercise partial blocks and the loop beyond a full block. Integer-valued
  // floats keep these sums exact regardless of reduction order.
  for (size_t count : {1, 3, 255, 256, 257, 1025}) {
    std::vector<float> left(count), right(count);
    float expected = 0;
    for (size_t i = 0; i < count; ++i) {
      left[i] = static_cast<int>(i % 7) - 3;
      right[i] = static_cast<int>(i % 11) - 5;
      expected += left[i] * right[i];
    }
    const auto status = cuda_dot_f32(left.data(), right.data(), count, &output);
    if (status != 0) {
      std::fprintf(stderr, "CUDA dot: %s\n", cuda_error_string(status));
      return 3;
    }
    if (output != expected) {
      std::fprintf(stderr, "dot(%zu): expected %g, got %g\n", count, expected,
                   output);
      return 4;
    }
  }
  return 0;
}
