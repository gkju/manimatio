#include <math/node_inputs.hpp>

namespace {
class Input final : public math::ComputationNode<int> {
  int value = 3;

public:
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

class Sum final : public math::ComputationNode<int> {
  math::NodeInputs<int, int> inputs;

public:
  Sum(std::shared_ptr<math::ComputationNode<int>> left,
      std::shared_ptr<math::ComputationNode<int>> right)
      : inputs(this, std::make_tuple(std::move(left), std::move(right))) {}
  int compute() const override {
    return inputs.evaluate([](int left, int right) { return left + right; });
  }
  math::NodeType get_node_type() const override {
    return math::NodeType::IntrinsicOp;
  }
  math::NodeDesc describe() const override {
    return {math::type_descriptor<int>(),
            math::IntrinsicDesc{math::IntrinsicOpType::Add, {}},
            {math::Backend::Cpu}};
  }
  std::vector<std::shared_ptr<const math::GraphNode>>
  get_children() const override {
    return inputs.children();
  }
};
} // namespace

int main() {
  using namespace math;
  auto input = std::make_shared<Input>();
  std::shared_ptr<const GraphNode> node = input;
  auto description = node->describe();
  if (!node->get_children().empty() ||
      node->get_node_type() != NodeType::Param ||
      !std::holds_alternative<ParamDesc>(description.node) ||
      description.result_type.cpp_type != typeid(int) ||
      std::get<ScalarKind>(description.result_type.value) != ScalarKind::I32)
    return 1;
  if (input->evaluate() != 3)
    return 2;
  input->set(4);
  input->set(5);
  if (input->evaluate() != 5)
    return 3;

  {
    auto doubled = std::make_shared<Sum>(input, input);
    Sum output(doubled, input);
    auto operands = doubled->get_children();
    if (operands.size() != 2 || operands[0] != input || operands[1] != input ||
        output.evaluate() != 15)
      return 4;
    input->set(6);
    if (output.evaluate() != 18)
      return 5;
  }
  if (input->dependent_count() != 0)
    return 6;
  input->set(7);
  if (input->evaluate() != 7)
    return 7;

  try {
    Sum invalid(input, nullptr);
    return 8;
  } catch (const std::invalid_argument &) {
    if (input->dependent_count() != 0)
      return 9;
  }
  return 0;
}
