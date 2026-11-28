module;

#include <concepts>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

export module math:expression;
import :ast;
import :nodes;
import :tensor_traits;

export namespace math {

template <typename T> class Expr : public detail::linear_map_call<T> {
protected:
  std::shared_ptr<ComputationNode<T>> node;

public:
  using value_type = T;

  Expr(std::shared_ptr<ComputationNode<T>> n) : node(std::move(n)) {
    if (!node)
      throw std::invalid_argument("Null expression node");
  }
  Expr(T value) : node(std::make_shared<ConstantNode<T>>(std::move(value))) {}
  T evaluate() const { return node->evaluate(); }

  std::shared_ptr<ComputationNode<T>> get_node() const { return node; }
};

template <typename T> class Param : public Expr<T> {
  std::shared_ptr<ParamNode<T>> val;

  // The inherited expression and the writable handle must share one node.
  explicit Param(std::shared_ptr<ParamNode<T>> parameter_node)
      : Expr<T>(parameter_node), val(std::move(parameter_node)) {}

public:
  Param(T value = T{})
      : Param(std::make_shared<ParamNode<T>>(std::move(value))) {}

  void track(const Expr<T> &expr) { val->track(expr.get_node()); }
  void untrack() { val->untrack(); }
  std::optional<Expr<T>> tracked_expression() const {
    if (auto source = val->tracked_source())
      return Expr<T>{std::move(source)};
    return std::nullopt;
  }

  Param &operator=(T value) {
    val->set(std::move(value));
    return *this;
  }
  // Promoted tensor results need an explicit astype before updating the node.
  Param &operator+=(T value)
    requires requires(const T &a, const T &b) {
      { a + b } -> std::convertible_to<T>;
    }
  {
    val->set(val->get() + value);
    return *this;
  }
  Param &operator-=(T value)
    requires requires(const T &a, const T &b) {
      { a - b } -> std::convertible_to<T>;
    }
  {
    val->set(val->get() - value);
    return *this;
  }
  Param &operator*=(T value)
    requires requires(const T &a, const T &b) {
      { a * b } -> std::convertible_to<T>;
    }
  {
    val->set(val->get() * value);
    return *this;
  }
  Param &operator/=(T value)
    requires requires(const T &a, const T &b) {
      { a / b } -> std::convertible_to<T>;
    }
  {
    val->set(val->get() / value);
    return *this;
  }
  Param &operator++()
    requires requires(const T &a) {
      { a + 1 } -> std::convertible_to<T>;
    }
  {
    val->set(val->get() + 1);
    return *this;
  }
  Expr<T> operator++(int)
    requires requires(const T &a) {
      { a + 1 } -> std::convertible_to<T>;
    }
  {
    T current_val = val->get();
    val->set(current_val + 1);
    return Expr<T>(current_val);
  }

  void set(T value) { val->set(std::move(value)); }
  T get() const { return val->get(); }
};
} // namespace math
