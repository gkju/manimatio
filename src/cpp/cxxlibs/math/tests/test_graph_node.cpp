#include <catch2/catch_test_macros.hpp>
#include <math/graph_node.hpp>
#include <math/node_inputs.hpp>
#include <memory>
#include <stdexcept>
#include <variant>

import math;

namespace {
using Op = math::IntrinsicOpType;

// A rewired input can alias an operand owned by another member of the node.
class OffsetParam final : public math::ParamNode<int> {
  math::NodeInputs<int> offset;

public:
  explicit OffsetParam(std::shared_ptr<math::ComputationNode<int>> source)
      : ParamNode(0), offset(this, std::make_tuple(std::move(source))) {}
  int compute() const override {
    return ParamNode::compute() +
           offset.evaluate([](int value) { return value; });
  }
  std::vector<std::shared_ptr<const math::GraphNode>>
  get_children() const override {
    auto operands = ParamNode::get_children();
    operands.push_back(offset.children().front());
    return operands;
  }
};

static_assert(!std::is_copy_constructible_v<math::ParamNode<int>>);
static_assert(!std::is_copy_assignable_v<math::ParamNode<int>>);
static_assert(!std::is_move_constructible_v<math::ConstantNode<int>>);
static_assert(!std::is_move_assignable_v<math::VarNode<int>>);
} // namespace

TEST_CASE(
    "Detaching an aliased operand preserves invalidation and cycle checks",
    "[math][graph]") {
  math::Param<int> source{3};
  auto dependent = std::make_shared<OffsetParam>(source.get_node());
  math::Expr<int> expression{dependent};
  auto output = expression * 2;
  dependent->track(source.get_node());
  REQUIRE(output.evaluate() == 12);

  REQUIRE(dependent->untrack());
  REQUIRE(output.evaluate() == 6);
  source = 5;
  REQUIRE(output.evaluate() == 10);
  REQUIRE_THROWS_AS(source.track(expression), std::invalid_argument);
  REQUIRE(source.get_node()->get_children().empty());

  dependent->track(source.get_node());
  REQUIRE(output.evaluate() == 20);
  REQUIRE(dependent->untrack());
  source = 7;
  REQUIRE(output.evaluate() == 14);
}

TEST_CASE("Shared graph headers preserve native edges and node identity",
          "[math][graph]") {
  int evaluations = 0;
  math::Param<int> input{2};
  auto callback = math::apply(
      [&](int value) {
        ++evaluations;
        return value;
      },
      input);
  auto sum = callback + callback;
  std::shared_ptr<const math::GraphNode> output = sum.get_node();
  auto operands = output->get_children();
  REQUIRE(operands.size() == 2);
  REQUIRE(operands[0] == callback.get_node());
  REQUIRE(operands[0] == operands[1]);
  REQUIRE(std::get<math::IntrinsicDesc>(output->describe().node).op == Op::Add);
  REQUIRE(std::holds_alternative<math::OpaqueFuncDesc>(
      operands[0]->describe().node));
  REQUIRE(operands[0]->describe().capabilities.contains(math::Backend::Cpu));
  auto parameter = operands[0]->get_children().front();
  REQUIRE(parameter.get() == input.get_node().get());
  REQUIRE(parameter->get_children().empty());
  auto tracked = math::Expr<int>{4};
  input.track(tracked);
  REQUIRE(parameter->get_children().front() == tracked.get_node());
  REQUIRE(evaluations == 0);
  REQUIRE(sum.evaluate() == 8);
  REQUIRE(evaluations == 1);
}

TEST_CASE("Retained nodes keep constant buffers alive without graph copies",
          "[math][graph]") {
  std::weak_ptr<const math::GraphNode> constant;
  std::shared_ptr<const math::GraphNode> node = [&] {
    auto values = math::tensor<float>({1, 2}).broadcast_to<3, 2>();
    math::Expr<decltype(values)> expression{values};
    constant = expression.get_node();
    return expression.get_node();
  }();
  REQUIRE_FALSE(constant.expired());
  auto desc = node->describe();
  auto type = std::get<math::TensorType>(desc.result_type.value);
  REQUIRE(type.shape.size() == 2);
  auto value = std::get<math::TensorConstantView>(
      std::get<math::ConstantDesc>(desc.node).value);
  REQUIRE(value.logical_shape == std::vector<std::size_t>{3, 2});
  REQUIRE(value.physical_strides == std::vector<std::size_t>{0, 1});
  REQUIRE(static_cast<const float *>(value.data)[1] == 2.f);
  node.reset();
  REQUIRE(constant.expired());
}

TEST_CASE("Native node descriptions retain attributes and declared dimensions",
          "[math][graph]") {
  math::Param<double> scalar{2.5};
  auto values = math::tensor<float>({scalar, 1});
  auto expanded = math::broadcast_to<3, 2>(values);
  auto cast = math::astype<double>(expanded);
  auto contraction =
      math::contract<math::axes<1>, math::axes<0>>(expanded, values);
  math::Param<math::Tensor<float, math::DynExtent, 2>> dynamic;
  auto attributes = [](const auto &expr) {
    return std::get<math::IntrinsicDesc>(expr.get_node()->describe().node)
        .attributes;
  };
  REQUIRE(std::get<math::TensorConstructAttributes>(attributes(values)).shape ==
          std::vector<std::size_t>{2});
  REQUIRE(
      std::get<math::BroadcastAttributes>(attributes(expanded)).target_shape ==
      std::vector<std::size_t>{3, 2});
  REQUIRE(std::holds_alternative<std::monostate>(attributes(cast)));
  REQUIRE(cast.get_node()->describe().result_type ==
          math::type_descriptor<math::Tensor<double, 3, 2>>());
  auto axes = std::get<math::ContractAttributes>(attributes(contraction));
  REQUIRE(axes.left_axes == std::vector<std::size_t>{1});
  REQUIRE(axes.right_axes == std::vector<std::size_t>{0});
  auto type = std::get<math::TensorType>(
      dynamic.get_node()->describe().result_type.value);
  REQUIRE(std::holds_alternative<math::DynamicDim>(type.shape[0]));
  REQUIRE(std::get<math::StaticDim>(type.shape[1]).value == 2);
}

TEST_CASE("CPU invalidation coalesces updates across shared operands",
          "[math][graph]") {
  int evaluations = 0;
  math::Param<int> input{2}, unrelated{0};
  auto shared = math::apply(
      [&](int value) {
        ++evaluations;
        return value;
      },
      input);
  auto left = shared + shared;
  auto right = shared * 3;
  auto output = left + right;
  REQUIRE(output.evaluate() == 10);
  REQUIRE(evaluations == 1);
  input.set(3);
  input = 4;
  REQUIRE(evaluations == 1);
  REQUIRE(output.evaluate() == 20);
  REQUIRE(output.evaluate() == 20);
  REQUIRE(evaluations == 2);
  unrelated = 9;
  REQUIRE(output.evaluate() == 20);
  REQUIRE(evaluations == 2);
  input += 1;
  REQUIRE(output.evaluate() == 25);
  REQUIRE(evaluations == 3);
}

TEST_CASE("CPU invalidation follows parameter rewiring and detachment",
          "[math][graph]") {
  math::Param<int> input{2}, source{3};
  int evaluations = 0;
  auto output = math::apply(
      [&](int value) {
        ++evaluations;
        return value * 2;
      },
      input);
  auto identity = input.get_node();
  REQUIRE(output.evaluate() == 4);
  REQUIRE(evaluations == 1);
  input.track(source);
  REQUIRE(input.get_node() == identity);
  REQUIRE(identity->get_children().front() == source.get_node());
  REQUIRE(output.evaluate() == 6);
  REQUIRE(evaluations == 2);
  REQUIRE_THROWS_AS(source.track(output), std::invalid_argument);
  REQUIRE(output.evaluate() == 6);
  REQUIRE(evaluations == 2);
  REQUIRE(source.get_node()->get_children().empty());
  source = 4;
  REQUIRE(output.evaluate() == 8);
  REQUIRE(evaluations == 3);
  input.untrack();
  REQUIRE(identity->get_children().empty());
  REQUIRE(output.evaluate() == 4);
  REQUIRE(evaluations == 4);
  source = 5;
  REQUIRE(output.evaluate() == 4);
  REQUIRE(evaluations == 4);
  input.track(source);
  input.set(6);
  REQUIRE(identity->get_children().empty());
  REQUIRE(output.evaluate() == 12);
  REQUIRE(evaluations == 5);
  source = 7;
  REQUIRE(output.evaluate() == 12);
  REQUIRE(evaluations == 5);
}
