#include "cuda_ext.h"
#include <cuda_runtime.h>
#include <limits>

namespace {
constexpr unsigned dot_block_size = 256;

// One block keeps the sample's reduction self-contained. Every thread reaches
// the barriers, including threads with no input elements.
__global__ void dot_kernel(const float *left, const float *right, size_t count,
                           float *output) {
  __shared__ float partial_sums[dot_block_size];
  const auto thread_index = threadIdx.x;
  float sum = 0;
  for (size_t i = thread_index; i < count; i += blockDim.x)
    sum += left[i] * right[i];
  partial_sums[thread_index] = sum;
  __syncthreads();

  for (unsigned offset = dot_block_size / 2; offset > 0; offset /= 2) {
    if (thread_index < offset)
      partial_sums[thread_index] += partial_sums[thread_index + offset];
    __syncthreads();
  }
  if (thread_index == 0)
    *output = partial_sums[0];
}
} // namespace

extern "C" int cuda_device_count(int *count) noexcept {
  return cudaGetDeviceCount(count);
}

extern "C" const char *cuda_error_string(int status) noexcept {
  return cudaGetErrorString(static_cast<cudaError_t>(status));
}

extern "C" int cuda_dot_f32(const float *left, const float *right, size_t count,
                            float *output) noexcept {
  // The allocation needs 2 * count + 1 floats; check before that can overflow.
  constexpr auto max_input_count =
      (std::numeric_limits<size_t>::max() / sizeof(float) - 1) / 2;
  if (!output || (count && (!left || !right)) || count > max_input_count)
    return cudaErrorInvalidValue;
  if (count == 0) {
    *output = 0;
    return cudaSuccess;
  }

  // A single allocation holds both inputs and the scalar output.
  float *device_storage = nullptr;
  auto status = cudaMalloc(&device_storage, (2 * count + 1) * sizeof(float));
  if (status != cudaSuccess)
    return status;
  auto *device_left = device_storage;
  auto *device_right = device_storage + count;
  auto *device_output = device_storage + 2 * count;

  // Stop on the first failure, but always release the allocation below.
  status = cudaMemcpy(device_left, left, count * sizeof(float),
                      cudaMemcpyHostToDevice);
  if (status == cudaSuccess)
    status = cudaMemcpy(device_right, right, count * sizeof(float),
                        cudaMemcpyHostToDevice);
  if (status == cudaSuccess) {
    dot_kernel<<<1, dot_block_size>>>(device_left, device_right, count,
                                      device_output);
    status = cudaGetLastError();
  }
  float dot_product = 0;
  if (status == cudaSuccess) {
    // This copy waits for the kernel and reports execution errors.
    status = cudaMemcpy(&dot_product, device_output, sizeof(float),
                        cudaMemcpyDeviceToHost);
  }
  const auto release_status = cudaFree(device_storage);
  if (status == cudaSuccess)
    status = release_status;
  if (status == cudaSuccess)
    *output = dot_product;
  return status;
}
