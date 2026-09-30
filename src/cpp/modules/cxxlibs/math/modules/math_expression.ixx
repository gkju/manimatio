module;

#include <concepts>
#include <memory>
#include <utility>

export module math:expression;
import :ast;
import :nodes;
import :tensor_traits;

export namespace math {

// Built-in nodes retain an operation tag for graph inspection and lowering.
// These helpers attach dependencies without evaluating their values.
template <typename T>
Expr<T> make_unary_builtin(IntrinsicOpType op, const Expr<T> &e) {
  return Expr<T>(std::make_shared<IntrinsicNode<T, T>>(op, e.get_node()));
}

template <typename R, typename T1, typename T2>
Expr<R> make_binary_builtin(IntrinsicOpType op, const Expr<T1> &a,
                            const Expr<T2> &b) {
  return Expr<R>(std::make_shared<IntrinsicNode<R, T1, T2>>(op, a.get_node(),
                                                            b.get_node()));
}

template <typename T> class Expr : public detail::linear_map_call<T> {
protected:
  std::shared_ptr<ComputationNode<T>> node;

public:
  using value_type = T;

  Expr(std::shared_ptr<ComputationNode<T>> n) : node(std::move(n)) {}
  Expr(T value) : node(std::make_shared<ConstantNode<T>>(value)) {}
  T evaluate() const { return node->evaluate(); }

  std::shared_ptr<ComputationNode<T>> get_node() const { return node; }

  friend Expr operator+(const Expr &l, const Expr &r)
    requires(!TensorLike<T>)
  {
    return make_binary_builtin<T>(IntrinsicOpType::Add, l, r);
  }

  friend Expr operator-(const Expr &l, const Expr &r)
    requires(!TensorLike<T>)
  {
    return make_binary_builtin<T>(IntrinsicOpType::Sub, l, r);
  }

  friend Expr operator*(const Expr &l, const Expr &r)
    requires(!TensorLike<T>)
  {
    return make_binary_builtin<T>(IntrinsicOpType::Mul, l, r);
  }

  friend Expr operator/(const Expr &l, const Expr &r)
    requires(!TensorLike<T>)
  {
    return make_binary_builtin<T>(IntrinsicOpType::Div, l, r);
  }

  template <typename U>
    requires(!TensorLike<T> && !TensorLike<U>)
  friend auto operator*(const Expr &l, const Expr<U> &r) {
    using R = decltype(std::declval<T>() * std::declval<U>());
    return make_binary_builtin<R>(IntrinsicOpType::Mul, l, r);
  }

  template <typename U>
    requires(!TensorLike<T> && !TensorLike<U>)
  friend auto operator+(const Expr &l, const Expr<U> &r) {
    using R = decltype(std::declval<T>() + std::declval<U>());
    return make_binary_builtin<R>(IntrinsicOpType::Add, l, r);
  }
};

template <typename T> class Param : public Expr<T> {
  std::shared_ptr<ParamNode<T>> val;

  // The inherited expression and the writable handle must share one node.
  explicit Param(std::shared_ptr<ParamNode<T>> v)
      : Expr<T>(v), val(std::move(v)) {}

public:
  Param(T value = T{}) : Param(std::make_shared<ParamNode<T>>(value)) {}

  void track(const Expr<T> &expr) { val->track(expr.get_node()); }
  void untrack() { val->untrack(); }

  Param &operator=(T value) {
    val->set(value);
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

  void set(T value) { val->set(value); }
  T get() const { return val->get(); }
};
} // namespace math
