#include "cuda_ext.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <print>
#include <stdexcept>
#include <variant>

import math;

namespace {
constexpr std::size_t vector_size = 3;
using Vector = math::Tensor<float, vector_size>;

// Recognize MatMul(Param<Vector>, Param<Vector>) and select the dot kernel.
// Descriptors let us select it without evaluating the expression.
auto lower_dot(const math::GraphNode &node) {
  const auto desc = node.describe();
  const auto *intrinsic = std::get_if<math::IntrinsicDesc>(&desc.node);
  const auto operands = node.get_children();
  if (!intrinsic || intrinsic->op != math::IntrinsicOpType::MatMul ||
      desc.result_type != math::type_descriptor<float>() ||
      operands.size() != 2)
    throw std::invalid_argument("Expected a float vector dot expression");
  for (const auto &operand : operands) {
    const auto input_desc = operand->describe();
    if (!std::holds_alternative<math::ParamDesc>(input_desc.node) ||
        input_desc.result_type != math::type_descriptor<Vector>() ||
        !operand->get_children().empty())
      throw std::invalid_argument("Expected two untracked float vector Params");
  }

  // The callable retains no graph nodes. Each call supplies the current values;
  // changing the expression's operations or edges requires lowering it again.
  return [](const Vector &left, const Vector &right) {
    // Pack logical elements because broadcast views can have zero strides.
    std::array<float, vector_size> left_values, right_values;
    for (std::size_t i = 0; i < vector_size; ++i) {
      left_values[i] = left[i];
      right_values[i] = right[i];
    }
    float dot_product = 0;
    const auto status = cuda_dot_f32(left_values.data(), right_values.data(),
                                     vector_size, &dot_product);
    if (status != 0)
      throw std::runtime_error(cuda_error_string(status));
    return dot_product;
  };
}
} // namespace

int main() try {
  math::Param<Vector> left{math::tensor<float>({1, 2, 3})};
  math::Param<Vector> right{math::tensor<float>({4, 5, 6})};
  auto expression = math::matmul(left, right);
  const auto cuda_dot = lower_dot(*expression.get_node());

  int device_count = 0;
  const auto device_status = cuda_device_count(&device_count);
  if (device_status != 0 || device_count == 0) {
    std::println("CUDA unavailable: {}", device_status
                                             ? cuda_error_string(device_status)
                                             : "no device");
    return 77; // CTest treats an unavailable GPU as a skipped test.
  }

  auto compare_dot = [&] {
    const auto gpu = cuda_dot(left.get(), right.get());
    const auto cpu = expression.evaluate();
    std::println("MatMul: CPU {}, CUDA {}", cpu, gpu);
    if (!(std::abs(gpu - cpu) <= 1e-5f))
      throw std::runtime_error("CUDA dot disagrees with CPU evaluation");
  };
  compare_dot();
  // Reuse the selected kernel with new inputs; the Expr still evaluates on CPU.
  left.set(math::tensor<float>({2, 4, 6}));
  compare_dot();
  return 0;
} catch (const std::exception &error) {
  std::println(stderr, "{}", error.what());
  return 1;
}
