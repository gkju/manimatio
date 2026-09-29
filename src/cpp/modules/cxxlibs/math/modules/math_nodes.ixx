module;

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

export module math:nodes;
import :ast;
import :node_desc;

export namespace math {

template <typename T> class ConstantNode : public ComputationNode<T> {
  const T value;

public:
  explicit ConstantNode(T val) : value(val) {}
  T compute() const override { return value; }
  NodeType get_node_type() const override { return NodeType::Constant; }
  std::vector<std::shared_ptr<const GraphNode>> get_children() const override {
    return {};
  }
};

template <typename T> class ValueNode : public ComputationNode<T> {
  T value;

public:
  ValueNode(T val) : value(val) {}
  T compute() const override { return value; }
  void set(T val) {
    value = val;
    this->cached_value = val;
    this->mark_dirty();
    this->is_dirty = false;
  }
  T get() const { return value; }

  std::vector<std::shared_ptr<const GraphNode>> get_children() const override {
    return {};
  }
};

// You may think of it as a uniform from OpenGL
// one significant feature manimatio adds is that you can redefine params to
// track expressions on the fly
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

  void track(std::shared_ptr<ComputationNode<T>> next) {
    if (!next)
      throw std::invalid_argument("ParamNode::track(null)");

    if (tracked_ == next)
      return;

    // TODO: reject if next transitively contains `this`/cycle detection
    detach();

    tracked_ = std::move(next);
    tracked_->add_dependent(this);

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

  std::vector<std::shared_ptr<const GraphNode>> get_children() const override {
    if (!tracked_)
      return {};

    return {tracked_};
  }

  NodeType get_node_type() const override { return NodeType::Param; }
};

template <typename T> class VarNode : public ValueNode<T> {
public:
  explicit VarNode(T val) : ValueNode<T>(val) {}

  NodeType get_node_type() const override { return NodeType::Var; }
};

template <typename R, typename... Args>
class IntrinsicNode : public ComputationNode<R> {
  IntrinsicOpType op_type;
  std::tuple<std::shared_ptr<ComputationNode<Args>>...> args;

public:
  IntrinsicNode(IntrinsicOpType op, std::shared_ptr<ComputationNode<Args>>... a)
      : op_type(op), args(std::move(a)...) {
    std::apply([this](auto &...child) { (child->add_dependent(this), ...); },
               args);
  }

  ~IntrinsicNode() override {
    std::apply([this](auto &...child) { (child->remove_dependent(this), ...); },
               args);
  }

  IntrinsicOpType get_op_type() const { return op_type; }

  R compute() const override {
    using namespace std; // Resolve ops to std by default
    if constexpr (sizeof...(Args) == 1) {

      auto x = std::get<0>(args)->evaluate();
      switch (op_type) {
      case IntrinsicOpType::Sin:
        return sin(x);
      case IntrinsicOpType::Cos:
        return cos(x);
      case IntrinsicOpType::Tan:
        return tan(x);
      case IntrinsicOpType::Asin:
        return asin(x);
      case IntrinsicOpType::Acos:
        return acos(x);
      case IntrinsicOpType::Atan:
        return atan(x);
      case IntrinsicOpType::Exp:
        return exp(x);
      case IntrinsicOpType::Log:
        return log(x);
      case IntrinsicOpType::Sqrt:
        return sqrt(x);
      case IntrinsicOpType::Abs:
        return abs(x);
      case IntrinsicOpType::Negate:
        return -x;
      default:
        break;
      }
    } else if constexpr (sizeof...(Args) == 2) {
      auto x = std::get<0>(args)->evaluate();
      auto y = std::get<1>(args)->evaluate();
      switch (op_type) {
      case IntrinsicOpType::Add:
        return x + y;
      case IntrinsicOpType::Sub:
        return x - y;
      case IntrinsicOpType::Mul:
        return x * y;
      case IntrinsicOpType::Div:
        return x / y;
      case IntrinsicOpType::Atan2:
        return atan2(x, y);
      case IntrinsicOpType::Pow:
        return pow(x, y);
      case IntrinsicOpType::Min:
        return min(x, y);
      case IntrinsicOpType::Max:
        return max(x, y);
      default:
        break;
      }
    }
    return R{}; // Fallback
  }

  std::vector<std::shared_ptr<const GraphNode>> get_children() const override {
    std::vector<std::shared_ptr<const GraphNode>> children;
    std::apply([&](const auto &...a) { (children.push_back(a), ...); }, args);
    return children;
  }

  NodeType get_node_type() const override { return NodeType::IntrinsicOp; }
};

template <typename R, typename F, typename... Args>
class FuncNode : public ComputationNode<R> {
  F func;
  std::tuple<std::shared_ptr<ComputationNode<Args>>...> args;

public:
  FuncNode(F f, std::tuple<std::shared_ptr<ComputationNode<Args>>...> a)
      : func(std::move(f)), args(std::move(a)) {
    std::apply(
        [this](const auto &...child) { (child->add_dependent(this), ...); },
        args);
  }

  ~FuncNode() override {
    std::apply(
        [this](const auto &...child) { (child->remove_dependent(this), ...); },
        args);
  }

  R compute() const override {
    return std::apply([&](const auto &...a) { return func(a->evaluate()...); },
                      args);
  }

  std::vector<std::shared_ptr<const GraphNode>> get_children() const override {
    std::vector<std::shared_ptr<const GraphNode>> children;
    std::apply([&](const auto &...a) { (children.push_back(a), ...); }, args);
    return children;
  }

  NodeType get_node_type() const override { return NodeType::OpaqueFunc; }
};
} // namespace math
