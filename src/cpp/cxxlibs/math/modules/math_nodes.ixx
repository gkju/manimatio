module;

#include <concepts>
#include <functional>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

export module math:nodes;
import :ast;
import :node_desc;
import :intrinsic;

export namespace math {

template <typename T> class ConstantNode : public ComputationNode<T> {
  const T value;

public:
  explicit ConstantNode(T val) : value(std::move(val)) {}
  T compute() const override { return value; }
  NodeType get_node_type() const override { return NodeType::Constant; }
  NodeDesc describe() const override {
    return {type_descriptor<T>(),
            ConstantDesc{constant_view(value)},
            {Backend::Cpu}};
  }
  std::vector<std::shared_ptr<const GraphNode>> get_children() const override {
    return {};
  }
};

template <typename T> class ValueNode : public ComputationNode<T> {
  T value;

public:
  ValueNode(T val) : value(std::move(val)) {}
  T compute() const override { return value; }
  void set(T val) {
    // A throwing assignment must leave dependent expressions dirty.
    this->mark_dirty();
    value = std::move(val);
    this->cached_value = value;
    this->is_dirty = false;
  }
  T get() const { return value; }

  std::vector<std::shared_ptr<const GraphNode>> get_children() const override {
    return {};
  }
};

// Switching between a stored value and an expression preserves node identity.
template <typename T> class ParamNode : public ValueNode<T> {
  std::shared_ptr<ComputationNode<T>> tracked_;

  void detach() noexcept {
    if (tracked_)
      tracked_->remove_dependent(this);
  }

public:
  explicit ParamNode(T value) : ValueNode<T>(std::move(value)) {}

  ~ParamNode() override { detach(); }

  T compute() const override {
    if (tracked_)
      return tracked_->evaluate();

    return ValueNode<T>::compute();
  }

  void track(std::shared_ptr<ComputationNode<T>> source_node) {
    if (!source_node)
      throw std::invalid_argument("ParamNode::track(null)");

    if (tracked_ == source_node)
      return;

    // Reject before detaching so a failed rewire preserves the old graph.
    if (source_node.get() == this || this->reaches_dependent(source_node.get()))
      throw std::invalid_argument("Parameter tracking would create a cycle");
    source_node->add_dependent(this);
    detach();
    tracked_ = std::move(source_node);
    this->mark_dirty();
  }

  bool untrack() {
    if (!tracked_)
      return false;

    detach();
    tracked_.reset();
    this->mark_dirty();
    return true;
  }

  void set(T value) {
    detach();
    tracked_.reset();

    ValueNode<T>::set(std::move(value));
  }

  T get() const { return this->evaluate(); }

  bool is_tracking() const noexcept { return static_cast<bool>(tracked_); }
  std::shared_ptr<ComputationNode<T>> tracked_source() const {
    return tracked_;
  }

  std::vector<std::shared_ptr<const GraphNode>> get_children() const override {
    if (!tracked_)
      return {};

    return {tracked_};
  }

  NodeType get_node_type() const override { return NodeType::Param; }
  NodeDesc describe() const override {
    return {type_descriptor<T>(), ParamDesc{}, {Backend::Cpu}};
  }
};

template <typename T> class VarNode : public ValueNode<T> {
public:
  explicit VarNode(T val) : ValueNode<T>(std::move(val)) {}

  NodeType get_node_type() const override { return NodeType::Var; }
  NodeDesc describe() const override {
    return {type_descriptor<T>(), VarDesc{}, {Backend::Cpu}};
  }
};

template <IntrinsicOpType Op, typename R, typename... Args>
class IntrinsicNode : public ComputationNode<R> {
  using Implementation = Intrinsic<Op, R(Args...)>;
  Implementation implementation;
  NodeInputs<Args...> inputs;

public:
  static_assert(
      std::same_as<
          R, std::invoke_result_t<const Implementation &, const Args &...>>,
      "Intrinsic implementation must return its declared result type");
  static_assert(
      (
          !requires(Implementation &op) { op.attributes(); } &&
          !requires(Implementation &&op) { std::move(op).attributes(); }) ||
          requires(const Implementation &op) {
            { op.attributes() } -> std::convertible_to<IntrinsicAttributes>;
          },
      "Intrinsic attributes() must be const and return IntrinsicAttributes");

  IntrinsicNode(Intrinsic<Op, R(Args...)> implementation,
                std::shared_ptr<ComputationNode<Args>>... args)
      : implementation(std::move(implementation)),
        inputs(this, std::make_tuple(std::move(args)...)) {}

  IntrinsicOpType get_op_type() const { return Op; }

  // Supplied values bypass dependency traversal and leave the node cache alone.
  R invoke(const Args &...values) const {
    if constexpr (Implementation::supported)
      return implementation(values...);
    else
      throw UnsupportedIntrinsic(Op);
  }
  R compute() const override {
    // Reject unsupported signatures before running any input callbacks.
    if constexpr (!Implementation::supported)
      throw UnsupportedIntrinsic(Op);
    else if constexpr (requires {
                         { implementation.evaluate_inputs(inputs) } -> std::same_as<R>;
                       })
      return implementation.evaluate_inputs(inputs);
    else
      return inputs.evaluate(
          [this](const Args &...values) { return invoke(values...); });
  }
  std::vector<std::shared_ptr<const GraphNode>> get_children() const override {
    return inputs.children();
  }
  NodeType get_node_type() const override { return NodeType::IntrinsicOp; }
  NodeDesc describe() const override {
    IntrinsicAttributes attributes;
    if constexpr (requires { implementation.attributes(); })
      attributes = implementation.attributes();
    CapabilitySet capabilities;
    if constexpr (Implementation::supported)
      capabilities = {Backend::Cpu};
    return {type_descriptor<R>(), IntrinsicDesc{Op, std::move(attributes)},
            capabilities};
  }
};

template <typename R, typename F, typename... Args>
class FuncNode : public ComputationNode<R> {
  F func;
  NodeInputs<Args...> inputs;

public:
  FuncNode(F f, std::tuple<std::shared_ptr<ComputationNode<Args>>...> args)
      : func(std::move(f)), inputs(this, std::move(args)) {}

  // Preserve apply's value arguments, including callbacks taking rvalue refs.
  R invoke(Args... values) const {
    return std::invoke(func, std::move(values)...);
  }
  R compute() const override {
    return inputs.evaluate(
        [this](Args &&...values) { return invoke(std::move(values)...); });
  }
  std::vector<std::shared_ptr<const GraphNode>> get_children() const override {
    return inputs.children();
  }
  NodeType get_node_type() const override { return NodeType::OpaqueFunc; }
  NodeDesc describe() const override {
    return {type_descriptor<R>(), OpaqueFuncDesc{}, {Backend::Cpu}};
  }
};
} // namespace math
