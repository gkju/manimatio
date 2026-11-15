#include "graph_expr_fixture.hpp"
#include <catch2/catch_test_macros.hpp>
#include <variant>

// This translation unit sees only headers, as a CUDA backend .cpp file can.
namespace {
class HeaderInput final : public math::ComputationNode<int> {
  int value;

public:
  explicit HeaderInput(int value) : value(value) {}
  void set(int next) {
    value = next;
    mark_dirty();
  }
  int compute() const override { return value; }
  std::size_t dependent_count() const { return dependents.size(); }
  math::NodeType get_node_type() const override {
    return math::NodeType::Param;
  }
  math::NodeDesc describe() const override {
    return {
        math::type_descriptor<int>(), math::ParamDesc{}, {math::Backend::Cpu}};
  }
  std::vector<std::shared_ptr<const math::GraphNode>>
  get_children() const override {
    return {};
  }
};
} // namespace

TEST_CASE("CUDA host code reads and evaluates the original Expr nodes",
          "[cuda][graph]") {
  auto graph = make_expr_fixture();
  auto output = graph.output;
  auto desc = output->describe();
  REQUIRE(std::get<math::IntrinsicDesc>(desc.node).op ==
          math::IntrinsicOpType::Add);
  REQUIRE(desc.result_type.cpp_type == typeid(int));
  REQUIRE(std::get<math::ScalarKind>(desc.result_type.value) ==
          math::ScalarKind::I32);
  REQUIRE(desc.capabilities.contains(math::Backend::Cpu));
  auto operands = output->get_children();
  REQUIRE(operands.size() == 2);
  REQUIRE(operands[0] == graph.input);
  REQUIRE(operands[0] == operands[1]);

  REQUIRE(output->evaluate() == 6);
  graph.set_input(4);
  graph.set_input(5);
  REQUIRE(output->evaluate() == 10);
  REQUIRE(output->evaluate() == 10);

  auto source = std::make_shared<HeaderInput>(7);
  graph.track_input(source);
  REQUIRE(source->dependent_count() == 1);
  REQUIRE(graph.input->get_children().front() == source);
  REQUIRE(output->evaluate() == 14);
  source->set(9);
  REQUIRE(output->evaluate() == 18);
  graph.untrack_input();
  REQUIRE(source->dependent_count() == 0);
  REQUIRE(graph.input->get_children().empty());
  REQUIRE(output->evaluate() == 10);
  source->set(11);
  REQUIRE(output->evaluate() == 10);
}

TEST_CASE("Header-defined computation nodes compose with the Expr API",
          "[cuda][graph]") {
  auto input = std::make_shared<HeaderInput>(3);
  auto expression = compose_expr(input);
  REQUIRE(expression->get_children().front() == input);
  REQUIRE(expression->evaluate() == 4);
  input->set(8);
  REQUIRE(expression->evaluate() == 9);
}
