#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <set>
#include <type_traits>
#include <variant>
#include <vector>

import smodel;
import math;

using smodel::Transform;

namespace {
struct TransformHandle {
  std::shared_ptr<math::ComputationNode<Transform>> node;
  using value_type = Transform;
  auto get_node() const { return node; }
};
} // namespace

TEST_CASE("Transform products accept graph handles without evaluate methods",
          "[smodel][transform][expr]") {
  using smodel::operator*;
  STATIC_REQUIRE(math::IsExpr<TransformHandle>);
  const math::Expr<Transform> constant{Transform::translation(1, 2, 3)};
  const TransformHandle handle{constant.get_node()};
  const auto constant_product = handle * Transform::translation(4, 0, 0);
  REQUIRE(std::holds_alternative<math::IntrinsicDesc>(
      constant_product.get_node()->describe().node));
  REQUIRE(constant_product.evaluate()[0, 3] == 5);

  math::Param<Transform> parameter{Transform::uniform_scale(2)};
  const TransformHandle input{parameter.get_node()};
  const auto product = input * Transform::translation(3, 0, 0);
  REQUIRE(product.evaluate()[0, 3] == 6);
  parameter = Transform::uniform_scale(4);
  REQUIRE(product.evaluate()[0, 3] == 12);

  REQUIRE_THROWS_AS(TransformHandle{} * Transform{}, std::invalid_argument);
  REQUIRE_THROWS_AS(Transform{} * TransformHandle{}, std::invalid_argument);
  REQUIRE_THROWS_AS(input * TransformHandle{}, std::invalid_argument);
}

TEST_CASE("Transform factories retain parameter dependencies",
          "[smodel][transform][expr]") {
  math::Param<float> angle{0};
  math::Param<double> scale{2};
  math::Param<double> x{3};
  const auto rotation = Transform::rotation_z(angle);
  const auto transform = Transform::translation(x, 4, 5) * rotation *
                         Transform::uniform_scale(scale);
  STATIC_REQUIRE(
      std::is_same_v<decltype(transform), const math::Expr<Transform>>);

  math::Param<Transform> tracked;
  tracked.track(transform);
  const auto initial = tracked.get().point(math::Vec3{{1, 0, 0}});
  REQUIRE(initial[0] == Catch::Approx(5));
  REQUIRE(initial[1] == Catch::Approx(4));
  REQUIRE(initial[2] == Catch::Approx(5));

  angle = static_cast<float>(std::numbers::pi / 2);
  scale = 3;
  x = -2;
  const auto animated = tracked.get().point(math::Vec3{{1, 0, 0}});
  REQUIRE(animated[0] == Catch::Approx(-2).margin(1e-6));
  REQUIRE(animated[1] == Catch::Approx(7));
  REQUIRE(animated[2] == Catch::Approx(5));
}

TEST_CASE("Transform expressions accept vector and transform parameters",
          "[smodel][transform][expr]") {
  math::Param<math::Vec3> offset{math::Vec3{{1, 2, 3}}};
  math::Param<Transform> parent{Transform::uniform_scale(2)};
  const auto translation = Transform::translation(offset);
  const auto placed = parent * translation;
  const auto mixed_left = Transform::uniform_scale(2) * translation;
  const auto mixed_right = translation * Transform::uniform_scale(2);
  REQUIRE(placed.evaluate()[1, 3] == 4);
  REQUIRE(mixed_left.evaluate()[1, 3] == 4);
  REQUIRE(mixed_right.evaluate()[1, 3] == 2);

  offset = math::Vec3{{4, 5, 6}};
  parent = Transform::uniform_scale(3);
  REQUIRE(placed.evaluate()[0, 3] == 12);
  REQUIRE(placed.evaluate()[1, 3] == 15);
  REQUIRE(placed.evaluate()[2, 3] == 18);
}

TEST_CASE("Transform construction does not evaluate its scalar inputs",
          "[smodel][transform][expr]") {
  int evaluations = 0;
  math::Param<double> input{0};
  const auto angle = math::apply(
      [&](double value) {
        ++evaluations;
        return value;
      },
      input);
  const auto rotation = Transform::rotation_x(angle);
  REQUIRE(evaluations == 0);
  REQUIRE(rotation.evaluate()[1, 1] == 1);
  REQUIRE(evaluations == 1);
  input = std::numbers::pi / 2;
  REQUIRE(rotation.evaluate()[2, 1] == Catch::Approx(1));
  REQUIRE(evaluations == 2);
}

TEST_CASE("Transform graphs expose numeric intrinsics and matrix descriptions",
          "[smodel][transform][expr]") {
  math::Param<double> angle{0.25};
  const auto transform =
      Transform::rotation_y(angle) * Transform::uniform_scale(2);
  const auto description = transform.get_node()->describe();
  const auto &matrix_type =
      std::get<math::TensorType>(description.result_type.value);
  REQUIRE(std::get<math::ScalarKind>(matrix_type.element) ==
          math::ScalarKind::F64);
  REQUIRE(matrix_type.shape.size() == 2);
  REQUIRE(std::get<math::StaticDim>(matrix_type.shape[0]).value == 4);
  REQUIRE(std::get<math::StaticDim>(matrix_type.shape[1]).value == 4);

  std::vector<std::shared_ptr<const math::GraphNode>> pending{
      transform.get_node()};
  std::set<const math::GraphNode *> visited;
  std::set<math::IntrinsicOpType> operations;
  while (!pending.empty()) {
    const auto node = pending.back();
    pending.pop_back();
    if (!visited.insert(node.get()).second)
      continue;
    const auto desc = node->describe();
    REQUIRE_FALSE(std::holds_alternative<math::OpaqueFuncDesc>(desc.node));
    if (const auto *intrinsic = std::get_if<math::IntrinsicDesc>(&desc.node)) {
      operations.insert(intrinsic->op);
      if (intrinsic->op == math::IntrinsicOpType::TensorConstruct)
        REQUIRE(desc.result_type.cpp_type == typeid(math::Matrix4x4));
    }
    for (const auto &child : node->get_children())
      pending.push_back(child);
  }
  REQUIRE(visited.contains(angle.get_node().get()));
  REQUIRE(operations.contains(math::IntrinsicOpType::Sin));
  REQUIRE(operations.contains(math::IntrinsicOpType::Cos));
  REQUIRE(operations.contains(math::IntrinsicOpType::TensorConstruct));
  REQUIRE(operations.contains(math::IntrinsicOpType::MatMul));
  REQUIRE(operations.contains(math::IntrinsicOpType::Cast));

  const math::Expr<Transform> constant{Transform::translation(1, 2, 3)};
  const auto constant_desc = constant.get_node()->describe();
  const auto &buffer = std::get<math::TensorConstantView>(
      std::get<math::ConstantDesc>(constant_desc.node).value);
  REQUIRE(buffer.logical_shape == std::vector<std::size_t>{4, 4});
  REQUIRE(buffer.physical_strides == std::vector<std::size_t>{4, 1});
  REQUIRE(static_cast<const double *>(buffer.data)[3] == 1);
}

TEST_CASE("Transform expressions preserve nonfinite parameter values",
          "[smodel][transform][expr]") {
  math::Param<double> x{0};
  const auto transform = Transform::translation(x, 0, 0);
  REQUIRE(transform.evaluate()[0, 3] == 0);
  x = std::numeric_limits<double>::infinity();
  REQUIRE(std::isinf(transform.evaluate()[0, 3]));
  x = 2;
  REQUIRE(transform.evaluate()[0, 3] == 2);
}

TEST_CASE(
    "Projective transform expressions compose and retain parameter updates",
    "[smodel][transform][expr]") {
  math::Param<double> depth{0.5};
  const auto matrix = math::tensor<double>(
      {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, depth, 1}});
  const auto projection = math::cast<Transform>(matrix);
  const auto expression = projection * Transform::translation(1, 0, 0);
  const math::Vec3 point{{1, 4, 2}};
  auto transformed = expression.evaluate().point(point);
  REQUIRE(transformed[0] == 1);
  REQUIRE(transformed[1] == 2);
  REQUIRE(transformed[2] == 1);
  depth = 1;
  transformed = expression.evaluate().point(point);
  REQUIRE(transformed[0] == Catch::Approx(2.0 / 3));
  REQUIRE(transformed[1] == Catch::Approx(4.0 / 3));
  REQUIRE(transformed[2] == Catch::Approx(2.0 / 3));
}
