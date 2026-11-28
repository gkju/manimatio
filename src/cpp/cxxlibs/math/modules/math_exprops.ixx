module;

#include <concepts>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

export module math:exprops;
import :ast;
import :nodes;
import :expression;
import :tensor_traits;
import :tensor_ops;
import :cpu_intrinsics;

export namespace math {

// Accept Expr, Param and other typed handles exposing a graph node.
template <typename T>
concept IsExpr = requires(const std::remove_cvref_t<T> &t) {
  typename std::remove_cvref_t<T>::value_type;
  { t.get_node() } -> std::convertible_to<std::shared_ptr<GraphNode>>;
};

template <typename T> struct extract_value_type {
  using type = std::remove_cvref_t<T>;
};

template <IsExpr T> struct extract_value_type<T> {
  using type = typename std::remove_cvref_t<T>::value_type;
};

template <typename T> using expr_value_t = typename extract_value_type<T>::type;

template <typename T> auto get_node_from(const T &value) {
  if constexpr (IsExpr<T>) {
    // Only Expr checks its node on construction; other handles can hold null,
    // and graph nodes take their operands as non-null.
    auto node = value.get_node();
    if (!node)
      throw std::invalid_argument("Null expression operand");
    return node;
  } else {
    return std::make_shared<ConstantNode<expr_value_t<T>>>(value);
  }
}

// The callback runs on the CPU at evaluation time. Its inputs remain visible in the graph.
// A returned reference is copied while the argument temporaries are still alive.
template <typename F, typename... Args>
  requires std::invocable<const std::decay_t<F> &, expr_value_t<Args>...> &&
           (!std::is_void_v<std::invoke_result_t<const std::decay_t<F> &, expr_value_t<Args>...>>)
auto apply(F &&function, const Args &...args) {
  using R = std::remove_cvref_t<
      std::invoke_result_t<const std::decay_t<F> &, expr_value_t<Args>...>>;
  auto input_nodes = std::make_tuple(get_node_from(args)...);

  auto node =
      std::make_shared<FuncNode<R, std::decay_t<F>, expr_value_t<Args>...>>(
          std::forward<F>(function), std::move(input_nodes));

  return Expr<R>(node);
}

} // namespace math

namespace math::detail {
template <typename T>
concept NeedsTensorCopy =
    TensorLike<T> && !IsExpr<T> && !is_tensor<std::remove_cvref_t<T>> &&
    !is_inline<std::remove_cvref_t<T>>;

// Arrays need an explicit std::string or tensor(...) to own their contents.
template <typename T>
concept CapturableOperand =
    NeedsTensorCopy<T> || std::copy_constructible<std::remove_cvref_t<T>>;

// The graph may outlive a view's buffer, so copy its elements into an owning Tensor.
template <CapturableOperand T> auto capture_operand(const T &value) {
  if constexpr (NeedsTensorCopy<T>) {
    return generate_tensor_result<element_t<T>, ResultKind::Tensor>(
        read_shape(value), [&](const auto &index) {
          return static_cast<element_t<T>>(indexed(value, index));
        });
  } else {
    return value;
  }
}
template <typename T>
using intrinsic_value_t =
    expr_value_t<decltype(capture_operand(std::declval<const T &>()))>;
} // namespace math::detail

export namespace math {
// Store attributes with the evaluator so describe() can inspect them later.
template <IntrinsicOpType Op, typename R, typename... A,
          detail::CapturableOperand... V>
  requires std::same_as<std::tuple<A...>,
                        std::tuple<detail::intrinsic_value_t<V>...>>
Expr<R> make_intrinsic(Intrinsic<Op, R(A...)> implementation,
                       const V &...values) {
  return Expr<R>(std::make_shared<IntrinsicNode<Op, R, A...>>(
      std::move(implementation),
      get_node_from(detail::capture_operand(values))...));
}

// An explicit result permits declaring custom signatures without a CPU default.
template <IntrinsicOpType Op, typename R, detail::CapturableOperand... V>
  requires(!std::is_void_v<R> &&
           std::default_initializable<
               Intrinsic<Op, R(detail::intrinsic_value_t<V>...)>>)
Expr<R> make_intrinsic(const V &...values) {
  return make_intrinsic(Intrinsic<Op, R(detail::intrinsic_value_t<V>...)>{},
                        values...);
}

// Attribute-bearing implementations must be supplied by the caller.
template <IntrinsicOpType Op, typename R = void, detail::CapturableOperand... V>
  requires(std::is_void_v<R> &&
           std::invocable<detail::default_intrinsic<Op>,
                          const detail::intrinsic_value_t<V> &...> &&
           !std::is_void_v<
               detail::intrinsic_result_t<Op, detail::intrinsic_value_t<V>...>>)
auto make_intrinsic(const V &...values)
    -> decltype(make_intrinsic<Op, detail::intrinsic_result_t<
                                       Op, detail::intrinsic_value_t<V>...>>(
        values...)) {
  using Result =
      detail::intrinsic_result_t<Op, detail::intrinsic_value_t<V>...>;
  return make_intrinsic<Op, Result>(values...);
}

#define MATH_EXPR_UNARY(name, Op)                                              \
  template <IsExpr A>                                                          \
  auto name(const A &a) -> decltype(make_intrinsic<IntrinsicOpType::Op>(a)) {  \
    return make_intrinsic<IntrinsicOpType::Op>(a);                             \
  }
#define MATH_EXPR_BINARY(name, Op)                                             \
  template <typename A, typename B>                                            \
    requires(IsExpr<A> || IsExpr<B>)                                           \
  auto name(const A &a, const B &b)                                            \
      -> decltype(make_intrinsic<IntrinsicOpType::Op>(a, b)) {                 \
    return make_intrinsic<IntrinsicOpType::Op>(a, b);                          \
  }
MATH_EXPR_BINARY(operator+, Add)
MATH_EXPR_BINARY(operator-, Sub)
MATH_EXPR_BINARY(operator*, Mul)
MATH_EXPR_BINARY(operator/, Div)
MATH_EXPR_BINARY(operator<, Less)
MATH_EXPR_UNARY(operator-, Negate)
MATH_EXPR_UNARY(sin, Sin)
MATH_EXPR_UNARY(cos, Cos)
MATH_EXPR_UNARY(tan, Tan)
MATH_EXPR_UNARY(asin, Asin)
MATH_EXPR_UNARY(acos, Acos)
MATH_EXPR_UNARY(atan, Atan)
MATH_EXPR_UNARY(exp, Exp)
MATH_EXPR_UNARY(log, Log)
MATH_EXPR_UNARY(sqrt, Sqrt)
MATH_EXPR_UNARY(abs, Abs)
MATH_EXPR_BINARY(atan2, Atan2)
MATH_EXPR_BINARY(hypot, Hypot)
MATH_EXPR_BINARY(pow, Pow)
MATH_EXPR_BINARY(min, Min)
MATH_EXPR_BINARY(max, Max)
MATH_EXPR_BINARY(matmul, MatMul)
#undef MATH_EXPR_UNARY
#undef MATH_EXPR_BINARY

// Both branches belong to the graph. Evaluation reads only the chosen branch.
template <typename A, typename B>
auto select(const Expr<bool> &condition, const A &yes, const B &no)
    -> decltype(make_intrinsic<IntrinsicOpType::Select>(condition, yes, no)) {
  return make_intrinsic<IntrinsicOpType::Select>(condition, yes, no);
}

// Indices are std::size_t operands and are bounds-checked at evaluation.
template <typename A, typename... I>
  requires(IsExpr<A> || ... || IsExpr<I>)
auto element(const A &a, const I &...indices)
    -> decltype(make_intrinsic<IntrinsicOpType::ElementAt>(a, indices...)) {
  return make_intrinsic<IntrinsicOpType::ElementAt>(a, indices...);
}
// A copy of a with one element replaced; a itself is never modified.
template <typename A, typename V, typename... I>
  requires((IsExpr<A> || IsExpr<V>) || ... || IsExpr<I>)
auto with_element(const A &a, const V &value, const I &...indices)
    -> decltype(make_intrinsic<IntrinsicOpType::WithElement>(a, value, indices...)) {
  return make_intrinsic<IntrinsicOpType::WithElement>(a, value, indices...);
}

// Match std::min/max's same-type overloads so Expr/Param win lookup.
template <IsExpr A>
auto min(const A &a, const A &b)
    -> decltype(make_intrinsic<IntrinsicOpType::Min>(a, b)) {
  return make_intrinsic<IntrinsicOpType::Min>(a, b);
}
template <IsExpr A>
auto max(const A &a, const A &b)
    -> decltype(make_intrinsic<IntrinsicOpType::Max>(a, b)) {
  return make_intrinsic<IntrinsicOpType::Max>(a, b);
}

// Convert the whole value; astype below converts tensor elements.
template <typename R, typename A>
  requires(!IsExpr<A> && requires(const A &a) { static_cast<R>(a); })
constexpr auto cast(const A &a) {
  return static_cast<R>(a);
}
template <typename R, IsExpr A> auto cast(const A &a) {
  if constexpr (std::same_as<R, expr_value_t<A>>)
    return Expr<R>{a.get_node()};
  else
    return make_intrinsic<IntrinsicOpType::Cast, R>(a);
}

template <typename R, IsExpr A>
  requires((!TensorLike<expr_value_t<A>> &&
            requires(const expr_value_t<A> &a) { static_cast<R>(a); }) ||
           (TensorLike<expr_value_t<A>> &&
            requires(const expr_value_t<A> &a) { math::astype<R>(a); }))
auto astype(const A &a) {
  if constexpr (TensorLike<expr_value_t<A>>) {
    using Result =
        decltype(math::astype<R>(std::declval<const expr_value_t<A> &>()));
    return math::cast<Result>(a);
  } else {
    return math::cast<R>(a);
  }
}
} // namespace math
