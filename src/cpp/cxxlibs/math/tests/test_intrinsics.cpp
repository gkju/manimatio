#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mdspan>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <typeindex>
#include <utility>
#include <variant>
#include <vector>

import math;

struct OnlyAdd {
  int value{};
  friend OnlyAdd operator+(OnlyAdd a, OnlyAdd b) { return {a.value + b.value}; }
};
struct Angle {
  float radians{};
  int unit{};
};
struct AdlAngle {
  float radians{};
  friend float sin(const AdlAngle &angle) { return std::sin(angle.radians); }
  friend float pow(const AdlAngle &angle, float exponent) {
    return std::pow(angle.radians, exponent);
  }
};
struct NoncopyableReader {
  float data[2]{2, 3};
  using value_type = float;
  using Shape = std::extents<std::size_t, 2>;
  NoncopyableReader() = default;
  NoncopyableReader(const NoncopyableReader &) = delete;
  static constexpr std::size_t rank() { return 1; }
  static constexpr std::size_t extent(std::size_t) { return 2; }
  float operator[](std::size_t i) const { return data[i]; }
};
struct UnknownValue {
  int value{};
};
struct CountedCopies {
  std::vector<int> values;
  static inline int copies = 0;
  CountedCopies() = default;
  explicit CountedCopies(std::vector<int> values) : values(std::move(values)) {}
  CountedCopies(const CountedCopies &other) : values(other.values) { ++copies; }
  CountedCopies &operator=(const CountedCopies &other) {
    values = other.values;
    ++copies;
    return *this;
  }
  CountedCopies(CountedCopies &&) = default;
  CountedCopies &operator=(CountedCopies &&) = default;
};
struct ConsumingConversion {
  operator float() && { return 1.f; }
};
struct NoAccumulation {
  int value{};
  friend NoAccumulation operator*(NoAccumulation a, NoAccumulation b) {
    return {a.value * b.value};
  }
  friend NoAccumulation operator+(NoAccumulation a, NoAccumulation b) {
    return {a.value + b.value};
  }
};

// A readable buffer need not have the same values as its raw allocation.
struct ScaledAccessor {
  using offset_policy = ScaledAccessor;
  using element_type = const float;
  using reference = float;
  using data_handle_type = const float *;
  float access(const float *data, std::size_t i) const { return 2 * data[i]; }
  const float *offset(const float *data, std::size_t i) const {
    return data + i;
  }
};
struct ScaledReader {
  float data[2]{1, 2};
  using value_type = float;
  using Shape = std::extents<std::size_t, 2>;
  static constexpr std::size_t rank() { return 1; }
  static constexpr std::size_t extent(std::size_t) { return 2; }
  float operator[](std::size_t i) const { return 2 * data[i]; }
  auto view() const {
    return std::mdspan<const float, Shape, std::layout_right, ScaledAccessor>{
        data};
  }
};

namespace math {
template <> TypeDesc type_descriptor<Angle>() {
  return {typeid(Angle), ScalarKind::F32};
}
template <> ConstantView constant_view(const Angle &value) {
  return ScalarConstantView{&value.radians};
}
template <> struct Intrinsic<IntrinsicOpType::Sin, float(Angle)> {
  static constexpr bool supported = true;
  float operator()(const Angle &a) const { return std::sin(a.radians); }
};
} // namespace math

namespace {
using Op = math::IntrinsicOpType;

template <typename T> math::IntrinsicDesc intrinsic(const math::Expr<T> &expr) {
  return std::get<math::IntrinsicDesc>(expr.get_node()->describe().node);
}

template <typename T>
concept HasMin = requires(const T &value) { math::min(value, value); };
template <typename T>
concept HasAbs = requires(const T &value) { math::abs(value); };
template <typename T>
concept HasSin = requires(const T &value) { math::sin(value); };
template <typename A, typename B>
concept Addable = requires(const A &a, const B &b) { a + b; };
template <typename T>
concept HasMatmul = requires(const T &value) { math::matmul(value, value); };
template <typename T>
concept FloatTensorEntry = requires(const T &value) {
  math::tensor<float>(std::extents<std::size_t, 1>{}, value);
};
template <Op Operation, typename R, typename... A>
concept DefaultIntrinsic = requires(const A &...values) {
  math::make_intrinsic<Operation, R>(values...);
};
template <typename A, typename B>
concept Selectable = requires(const math::Expr<bool> &condition, const A &yes, const B &no) {
  math::select(condition, yes, no);
};
template <typename F, typename... A>
concept Applicable = requires(F function, const A &...args) { math::apply(function, args...); };
template <typename A, typename... I>
concept HasElement = requires(const A &value, const I &...indices) { math::element(value, indices...); };
template <typename R, typename... V>
concept Constructible = requires(const V &...values) { math::construct<R>(values...); };

auto walk(const std::shared_ptr<const math::GraphNode> &root) {
  std::vector<std::shared_ptr<const math::GraphNode>> nodes{root};
  for (std::size_t i = 0; i < nodes.size(); ++i)
    for (auto child : nodes[i]->get_children()) {
      bool seen = false;
      for (const auto &node : nodes)
        seen |= node == child;
      if (!seen)
        nodes.push_back(std::move(child));
    }
  return nodes;
}
} // namespace

TEST_CASE("Element intrinsics read and replace individual tensor values", "[math][intrinsics][tensor]") {
  const auto input = math::tensor<int>({1, 2}).broadcast_to<2, 2>();
  math::Param<std::size_t> row{1};
  const auto edited = math::with_element(input, 9, row, 0uz);
  const auto value = math::element(edited, 1uz, 0uz);
  REQUIRE(intrinsic(edited).op == Op::WithElement);
  REQUIRE(intrinsic(value).op == Op::ElementAt);
  REQUIRE(value.evaluate() == 9);
  REQUIRE(input[1, 0] == 1);
  REQUIRE(edited.evaluate()[0, 0] == 1);
  row = 0;
  REQUIRE(value.evaluate() == 1);
  row = 2;
  REQUIRE_THROWS_AS(edited.evaluate(), std::out_of_range);
  REQUIRE_THROWS_AS(math::element(math::Expr{input}, 0uz, 2uz).evaluate(), std::out_of_range);
  STATIC_REQUIRE_FALSE(HasElement<math::Expr<math::Vec3>, int>);
  STATIC_REQUIRE_FALSE(HasElement<math::Expr<math::Vec3>, std::size_t, std::size_t>);
  STATIC_REQUIRE_FALSE(HasElement<math::Vec3, std::size_t>);
}

TEST_CASE("Select exposes both branches and only evaluates the chosen one", "[math][intrinsics]") {
  math::Param<bool> condition{false};
  int calls = 0;
  auto branch = math::apply(
      [&](int x) {
        ++calls;
        return x;
      },
      math::Expr<int>{3});
  auto choice = math::make_intrinsic<math::IntrinsicOpType::Select>(condition, branch, 4);
  REQUIRE(choice.get_node()->get_children()[1] == branch.get_node());
  REQUIRE(choice.evaluate() == 4);
  REQUIRE(calls == 0);
  condition = true;
  REQUIRE(choice.evaluate() == 3);
  REQUIRE(calls == 1);
  STATIC_REQUIRE(Selectable<math::Expr<int>, int>);
  STATIC_REQUIRE_FALSE(Selectable<math::Expr<int>, std::string>);
  STATIC_REQUIRE_FALSE(Selectable<math::Expr<int>, double>);
}

TEST_CASE("A clean Select never returns a stale value from a branch updated while unchosen", "[math][intrinsics]") {
  math::Param<bool> condition{false};
  math::Param<int> input{1};
  int calls = 0;
  auto choice = math::select(condition,
                             math::apply(
                                 [&](int value) {
                                   ++calls;
                                   return value;
                                 },
                                 input),
                             0);
  REQUIRE(choice.evaluate() == 0);
  // The unchosen branch is still dirty, so the second update stops there.
  input = 2;
  input = 3;
  condition = true;
  REQUIRE(choice.evaluate() == 3);
  REQUIRE(calls == 1);
  condition = false;
  REQUIRE(choice.evaluate() == 0);
  input = 4;
  input = 5;
  condition = true;
  REQUIRE(choice.evaluate() == 5);
  REQUIRE(calls == 2);
}

TEST_CASE("Less compares integers of mixed signedness by value", "[math][intrinsics]") {
  REQUIRE((math::Expr<int>{-1} < 1u).evaluate());
  REQUIRE_FALSE((math::Expr<unsigned>{1u} < -1).evaluate());
  REQUIRE((math::Expr<long long>{-1} < std::uint64_t{0}).evaluate());
  REQUIRE((math::Expr<double>{-0.5} < 0u).evaluate());
  REQUIRE((math::Expr<bool>{false} < true).evaluate());
}

TEST_CASE("Descriptors retain numeric widths and exact host representations",
          "[math][intrinsics][descriptor]") {
  auto check = []<typename T>(math::ScalarKind kind) {
    auto type = math::type_descriptor<T>();
    REQUIRE(type.cpp_type == std::type_index(typeid(T)));
    REQUIRE(std::get<math::ScalarKind>(type.value) == kind);
    REQUIRE(math::type_descriptor<const T &>() == type);
  };
  check.operator()<bool>(math::ScalarKind::Bool);
  check.operator()<std::int8_t>(math::ScalarKind::I8);
  check.operator()<std::uint8_t>(math::ScalarKind::U8);
  check.operator()<std::int16_t>(math::ScalarKind::I16);
  check.operator()<std::uint16_t>(math::ScalarKind::U16);
  check.operator()<std::int32_t>(math::ScalarKind::I32);
  check.operator()<std::uint32_t>(math::ScalarKind::U32);
  check.operator()<std::int64_t>(math::ScalarKind::I64);
  check.operator()<std::uint64_t>(math::ScalarKind::U64);
  check.operator()<float>(math::ScalarKind::F32);
  check.operator()<double>(math::ScalarKind::F64);

  auto scalar_tensor_type = math::type_descriptor<math::Tensor<float>>();
  REQUIRE(std::get<math::TensorType>(scalar_tensor_type.value).shape.empty());
  REQUIRE(scalar_tensor_type != math::type_descriptor<float>());
  auto vector_type = math::type_descriptor<math::Vec<float, 2>>();
  auto tensor_type = math::type_descriptor<math::Tensor<float, 2>>();
  REQUIRE(vector_type.value == tensor_type.value);
  REQUIRE(vector_type.cpp_type != tensor_type.cpp_type);
  REQUIRE(std::holds_alternative<math::OpaqueType>(
      math::type_descriptor<UnknownValue>().value));
}

TEST_CASE("Mixed scalar expressions preserve promotion at every node",
          "[math][intrinsics]") {
  math::Param<int> count{3};
  math::Param<float> scale{0.5f};
  auto product = count * scale;
  auto widened = product + 0.25;
  auto sine = math::sin(count);
  const auto hypotenuse = math::hypot(count, 4.);
  REQUIRE(intrinsic(hypotenuse).op == Op::Hypot);
  REQUIRE(hypotenuse.evaluate() == 5);
  auto difference = 7.5 - count;
  auto ratio = count / 2.0;
  STATIC_REQUIRE(std::same_as<decltype(product), math::Expr<float>>);
  STATIC_REQUIRE(std::same_as<decltype(widened), math::Expr<double>>);
  STATIC_REQUIRE(std::same_as<decltype(sine), math::Expr<double>>);
  STATIC_REQUIRE(std::same_as<decltype(difference), math::Expr<double>>);
  STATIC_REQUIRE(std::same_as<decltype(ratio), math::Expr<double>>);
  REQUIRE(widened.evaluate() == Catch::Approx(1.75));
  REQUIRE(sine.evaluate() == Catch::Approx(std::sin(3)));
  REQUIRE(difference.evaluate() == 4.5);
  REQUIRE(ratio.evaluate() == 1.5);
  REQUIRE(math::min(count, scale).evaluate() == 0.5f);
  REQUIRE(math::max(scale, count).evaluate() == 3.f);
  count = 1;
  REQUIRE(widened.evaluate() == Catch::Approx(0.75));
  REQUIRE(sine.evaluate() == Catch::Approx(std::sin(1)));

  math::Expr<std::int16_t> small{7};
  STATIC_REQUIRE(std::same_as<decltype(small + small), math::Expr<int>>);
  REQUIRE((small + small).evaluate() == 14);
  auto narrowed = math::astype<int>(widened);
  REQUIRE(narrowed.evaluate() == 0);
  REQUIRE(intrinsic(narrowed).op == Op::Cast);
  REQUIRE(
      std::holds_alternative<std::monostate>(intrinsic(narrowed).attributes));
  REQUIRE(narrowed.get_node()->describe().result_type ==
          math::type_descriptor<int>());
}

TEST_CASE("Expr min and max participate in standard overload lookup",
          "[math][intrinsics]") {
  using std::max;
  using std::min;
  math::Expr<double> a{1.}, b{2.};
  STATIC_REQUIRE(std::same_as<decltype(min(a, b)), math::Expr<double>>);
  STATIC_REQUIRE(std::same_as<decltype(max(a, b)), math::Expr<double>>);
  REQUIRE(min(a, b).evaluate() == 1.);
  REQUIRE(max(a, b).evaluate() == 2.);
  math::Param<double> p{3.}, q{4.};
  auto maximum = max(p, q);
  REQUIRE(maximum.evaluate() == 4.);
  p = 5.;
  REQUIRE(maximum.evaluate() == 5.);

  // std is also an associated namespace of Expr<std::string>.
  math::Expr<std::string> text{std::string("a")}, suffix{std::string("z")};
  REQUIRE(min(text, suffix).evaluate() == "a");
  REQUIRE(max(text, suffix).evaluate() == "z");
  auto left = math::tensor<float>({1, 4});
  auto right = math::tensor<float>({2, 3});
  auto lower = min(left, right);
  auto upper = max(left, right);
  REQUIRE(lower[0] == 1.f);
  REQUIRE(lower[1] == 3.f);
  REQUIRE(upper[0] == 2.f);
  REQUIRE(upper[1] == 4.f);
}

TEST_CASE("Min and max compare in their common value type",
          "[math][intrinsics]") {
  math::Expr<short> a{1}, b{2};
  STATIC_REQUIRE(std::same_as<decltype(math::min(a, b)), math::Expr<short>>);
  STATIC_REQUIRE(std::same_as<decltype(a + b), math::Expr<int>>);
  REQUIRE(math::min(a, b).evaluate() == 1);
  REQUIRE(math::max(a, b).evaluate() == 2);

  math::Expr<int> negative{-1};
  math::Expr<unsigned> positive{2u};
  STATIC_REQUIRE(std::same_as<decltype(math::min(negative, positive)),
                              math::Expr<unsigned>>);
  REQUIRE(math::min(negative, positive).evaluate() == 2u);
  REQUIRE(math::max(negative, positive).evaluate() ==
          std::numeric_limits<unsigned>::max());
  REQUIRE(math::min(negative, math::astype<int>(positive)).evaluate() == -1);
}

TEST_CASE("Intrinsic operands require a value copy or a reader snapshot",
          "[math][intrinsics]") {
  STATIC_REQUIRE_FALSE(Addable<math::Expr<float>, std::unique_ptr<int>>);
  STATIC_REQUIRE_FALSE(Addable<math::Param<int>, int[3]>);
  STATIC_REQUIRE_FALSE(Addable<math::Expr<std::string>, char[16]>);

  math::Param<std::string> prefix{std::string("prefix ")};
  auto text = [&] {
    char buffer[16] = "suffix";
    return prefix + std::string(buffer);
  }();
  REQUIRE(text.evaluate() == "prefix suffix");
  prefix = std::string("updated ");
  REQUIRE(text.evaluate() == "updated suffix");

  NoncopyableReader reader;
  math::Param<float> scale{2.f};
  auto values = reader * scale;
  reader.data[0] = 20.f;
  REQUIRE(values.evaluate()[0] == 4.f);
  scale = 3.f;
  REQUIRE(values.evaluate()[0] == 6.f);
}

TEST_CASE("Plain tensors and Expr use the same scalar ADL functions",
          "[math][intrinsics][tensor]") {
  math::Tensor<AdlAngle, 2> values{{AdlAngle{1.f}, AdlAngle{2.f}}};
  auto plain_sine = math::sin(values);
  auto plain_power = math::pow(values, 2.f);
  math::Expr<decltype(values)> input{values};
  auto sine = math::sin(input);
  auto power = math::pow(input, 2.f);
  STATIC_REQUIRE(std::same_as<decltype(plain_sine), math::Tensor<float, 2>>);
  REQUIRE(plain_sine[1] == Catch::Approx(std::sin(2.f)));
  REQUIRE(sine.evaluate()[1] == plain_sine[1]);
  REQUIRE(plain_power[1] == 4.f);
  REQUIRE(power.evaluate()[1] == plain_power[1]);
}

TEST_CASE("Intrinsic inspection preserves sharing and never evaluates",
          "[math][intrinsics][descriptor]") {
  int calls = 0;
  math::Param<int> input{4};
  auto counted = math::apply(
      [&](int value) {
        ++calls;
        return value;
      },
      input);
  auto sum = counted + counted;
  auto children = sum.get_node()->get_children();
  REQUIRE(children.size() == 2);
  REQUIRE(children[0] == children[1]);
  REQUIRE(children[0] == counted.get_node());
  auto desc = sum.get_node()->describe();
  REQUIRE(std::get<math::IntrinsicDesc>(desc.node).op == Op::Add);
  REQUIRE(desc.result_type == math::type_descriptor<int>());
  REQUIRE(desc.capabilities.contains(math::Backend::Cpu));
  REQUIRE_FALSE(desc.capabilities.contains(math::Backend::Jit));
  REQUIRE_FALSE(desc.capabilities.contains(math::Backend::Cuda));
  REQUIRE_FALSE(desc.capabilities.contains(math::Backend::CuBlas));
  REQUIRE(std::holds_alternative<math::OpaqueFuncDesc>(
      counted.get_node()->describe().node));
  REQUIRE(counted.get_node()->describe().capabilities.contains(
      math::Backend::Cpu));
  REQUIRE(counted.get_node()->get_children().front() == input.get_node());
  REQUIRE(std::holds_alternative<math::ParamDesc>(
      input.get_node()->describe().node));
  REQUIRE(walk(sum.get_node()).size() == 3);
  REQUIRE(calls == 0);
  REQUIRE(sum.evaluate() == 8);
  REQUIRE(sum.evaluate() == 8);
  REQUIRE(calls == 1);
  input.set(6);
  REQUIRE(sum.evaluate() == 12);
  REQUIRE(calls == 2);
}

TEST_CASE("Constant descriptors borrow scalar and strided tensor contents",
          "[math][intrinsics][descriptor]") {
  math::Expr<std::uint64_t> scalar{std::numeric_limits<std::uint64_t>::max()};
  auto desc = scalar.get_node()->describe();
  auto view = std::get<math::ScalarConstantView>(
      std::get<math::ConstantDesc>(desc.node).value);
  REQUIRE(*static_cast<const std::uint64_t *>(view.data) ==
          std::numeric_limits<std::uint64_t>::max());

  auto values = math::tensor<float>({1, 2, 3}).broadcast_to<2, 3>();
  math::Expr<decltype(values)> expression{values};
  auto tensor_desc = expression.get_node()->describe();
  auto tensor_view = std::get<math::TensorConstantView>(
      std::get<math::ConstantDesc>(tensor_desc.node).value);
  REQUIRE(tensor_view.data == values.view().data_handle());
  REQUIRE(tensor_view.logical_shape == std::vector<std::size_t>{2, 3});
  REQUIRE(tensor_view.physical_strides == std::vector<std::size_t>{0, 1});
  REQUIRE(static_cast<const float *>(tensor_view.data)[2] == 3.f);

  math::Expr<UnknownValue> opaque{UnknownValue{3}};
  REQUIRE(std::holds_alternative<std::monostate>(
      std::get<math::ConstantDesc>(opaque.get_node()->describe().node).value));
}

TEST_CASE("Dynamic descriptors do not capture current parameter dimensions",
          "[math][intrinsics][descriptor]") {
  using Value = math::Tensor<int, math::DynExtent, 3>;
  math::Param<Value> parameter{Value(2)};
  auto expression = math::sin(parameter);
  auto initial_descriptor = expression.get_node()->describe();
  auto tensor_type =
      std::get<math::TensorType>(initial_descriptor.result_type.value);
  REQUIRE(std::holds_alternative<math::DynamicDim>(tensor_type.shape[0]));
  REQUIRE(std::get<math::StaticDim>(tensor_type.shape[1]).value == 3);
  REQUIRE(std::get<math::ScalarKind>(tensor_type.element) ==
          math::ScalarKind::F64);
  parameter = Value(4);
  REQUIRE(expression.get_node()->describe().result_type ==
          initial_descriptor.result_type);
  REQUIRE(expression.evaluate().extent(0) == 4);
}

TEST_CASE("Matmul and contraction remain single semantic nodes",
          "[math][intrinsics][tensor]") {
  using Left = math::Tensor<int, 2, 3>;
  using Right = math::Tensor<float, 3, 2>;
  math::Param<Left> left{math::tensor<int>({{1, 2, 3}, {4, 5, 6}})};
  math::Param<Right> right{math::tensor<float>({{1, 0}, {0, 1}, {1, 1}})};
  auto product = math::matmul(left, right);
  auto contraction = math::contract<math::axes<1>, math::axes<0>>(left, right);
  STATIC_REQUIRE(
      std::same_as<decltype(product), math::Expr<math::Tensor<float, 2, 2>>>);
  REQUIRE(intrinsic(product).op == Op::MatMul);
  REQUIRE(intrinsic(contraction).op == Op::Contract);
  REQUIRE(walk(product.get_node()).size() == 3);
  REQUIRE(walk(contraction.get_node()).size() == 3);
  REQUIRE(product.get_node()->get_children()[0] == left.get_node());
  REQUIRE(product.get_node()->get_children()[1] == right.get_node());
  auto axes =
      std::get<math::ContractAttributes>(intrinsic(contraction).attributes);
  REQUIRE(axes.left_axes == std::vector<std::size_t>{1});
  REQUIRE(axes.right_axes == std::vector<std::size_t>{0});
  REQUIRE(product.evaluate()[1, 1] == 11.f);
  REQUIRE(contraction.evaluate()[1, 1] == 11.f);
  left = math::tensor<int>({{2, 4, 6}, {8, 10, 12}});
  REQUIRE(product.evaluate()[1, 1] == 22.f);
  REQUIRE(contraction.evaluate()[1, 1] == 22.f);
}

TEST_CASE("Tensor constructors casts and broadcasting stay inspectable",
          "[math][intrinsics][tensor]") {
  math::Param<double> value{2.5};
  auto values = math::tensor<float>({value, 1});
  auto expanded = math::broadcast_to<3, 2>(values);
  auto sine = math::sin(expanded * expanded);
  REQUIRE(intrinsic(values).op == Op::TensorConstruct);
  REQUIRE(
      std::get<math::TensorConstructAttributes>(intrinsic(values).attributes)
          .shape == std::vector<std::size_t>{2});
  REQUIRE(std::get<math::BroadcastAttributes>(intrinsic(expanded).attributes)
              .target_shape == std::vector<std::size_t>{3, 2});
  // A cast's destination is its result type; it carries no attributes.
  auto widened = math::astype<double>(expanded);
  REQUIRE(std::holds_alternative<std::monostate>(intrinsic(widened).attributes));
  REQUIRE(widened.get_node()->describe().result_type ==
          math::type_descriptor<math::Tensor<double, 3, 2>>());
  bool found_cast = false;
  for (const auto &node : walk(sine.get_node())) {
    auto desc = node->describe();
    REQUIRE_FALSE(std::holds_alternative<math::OpaqueFuncDesc>(desc.node));
    if (auto op = std::get_if<math::IntrinsicDesc>(&desc.node))
      found_cast |= op->op == Op::Cast;
  }
  REQUIRE(found_cast);
  REQUIRE(sine.evaluate()[2, 0] == Catch::Approx(std::sin(6.25f)));
  value = 3;
  REQUIRE(sine.evaluate()[2, 0] == Catch::Approx(std::sin(9.f)));
}

TEST_CASE("Intrinsic builders require explicit attributes when needed",
          "[math][intrinsics]") {
  using Value = math::Tensor<float, 2>;
  STATIC_REQUIRE_FALSE(
      DefaultIntrinsic<Op::BroadcastTo, Value, math::Expr<Value>>);
  STATIC_REQUIRE_FALSE(
      DefaultIntrinsic<Op::TensorConstruct, Value, math::Expr<float>, float>);
  STATIC_REQUIRE_FALSE(DefaultIntrinsic<Op::Contract, float, math::Expr<Value>,
                                        math::Expr<Value>>);
  STATIC_REQUIRE(DefaultIntrinsic<Op::Sin, float, math::Expr<float>>);
  using Broadcast = math::Intrinsic<Op::BroadcastTo, Value(Value)>;
  auto expression = math::make_intrinsic(Broadcast{Value::Shape{}},
                                         math::tensor<float>({1, 2}));
  REQUIRE(expression.evaluate()[1] == 2.f);
}

TEST_CASE("Custom intrinsic signatures require only their own implementation",
          "[math][intrinsics]") {
  math::Param<OnlyAdd> a{OnlyAdd{2}};
  auto sum = a + OnlyAdd{3};
  REQUIRE(sum.evaluate().value == 5);
  REQUIRE(intrinsic(sum).op == Op::Add);
  STATIC_REQUIRE_FALSE(HasSin<math::Expr<OnlyAdd>>);
  STATIC_REQUIRE_FALSE(HasMin<math::Expr<OnlyAdd>>);
  STATIC_REQUIRE_FALSE(HasAbs<math::Expr<std::uint64_t>>);
  STATIC_REQUIRE_FALSE(Addable<math::Expr<float>, std::string>);

  math::Expr<Angle> angle_constant{Angle{0.5f}};
  auto angle_desc = angle_constant.get_node()->describe();
  REQUIRE(angle_desc.result_type.cpp_type == std::type_index(typeid(Angle)));
  REQUIRE(std::get<math::ScalarKind>(angle_desc.result_type.value) ==
          math::ScalarKind::F32);
  auto angle_view = std::get<math::ScalarConstantView>(
      std::get<math::ConstantDesc>(angle_desc.node).value);
  REQUIRE(*static_cast<const float *>(angle_view.data) == 0.5f);
  math::Param<Angle> angle{Angle{0.5f}};
  auto sine = math::make_intrinsic<Op::Sin, float>(angle);
  REQUIRE(sine.evaluate() == Catch::Approx(std::sin(0.5f)));
  REQUIRE(
      sine.get_node()->describe().capabilities.contains(math::Backend::Cpu));
  angle = Angle{1.f};
  REQUIRE(sine.evaluate() == Catch::Approx(std::sin(1.f)));

  math::Expr<UnknownValue> input{UnknownValue{3}};
  auto unsupported = math::make_intrinsic<Op::Sin, UnknownValue>(input);
  REQUIRE_FALSE(unsupported.get_node()->describe().capabilities.contains(
      math::Backend::Cpu));
  REQUIRE_THROWS_AS(unsupported.evaluate(), math::UnsupportedIntrinsic);
  auto narrowing = math::make_intrinsic<Op::Sin, int>(math::Expr<int>{1});
  REQUIRE_THROWS_AS(narrowing.evaluate(), math::UnsupportedIntrinsic);
}

TEST_CASE("Unsupported tensor signatures remain inspectable",
          "[math][intrinsics][tensor]") {
  auto check_unsupported = [](const auto &expression) {
    REQUIRE_FALSE(expression.get_node()->describe().capabilities.contains(
        math::Backend::Cpu));
    REQUIRE_THROWS_AS(expression.evaluate(), math::UnsupportedIntrinsic);
  };

  SECTION("Construction cannot consume its input values") {
    using Build = math::Intrinsic<Op::TensorConstruct,
                                  math::Tensor<float, 1>(ConsumingConversion)>;
    STATIC_REQUIRE_FALSE(Build::supported);
    STATIC_REQUIRE_FALSE(FloatTensorEntry<math::Expr<ConsumingConversion>>);
    math::Expr<ConsumingConversion> input{ConsumingConversion{}};
    check_unsupported(
        math::make_intrinsic(Build{std::extents<std::size_t, 1>{}}, input));
  }

  SECTION("Contraction requires an element product") {
    using Value = math::Tensor<UnknownValue, 2>;
    using Contract = math::Intrinsic<Op::Contract, UnknownValue(Value, Value)>;
    STATIC_REQUIRE_FALSE(Contract::supported);
    STATIC_REQUIRE_FALSE(HasMatmul<Value>);
    STATIC_REQUIRE_FALSE(HasMatmul<math::Expr<Value>>);
    math::Expr<Value> input{Value{}};
    check_unsupported(math::make_intrinsic(Contract{{{0}, {0}}}, input, input));
    check_unsupported(
        math::make_intrinsic<Op::MatMul, UnknownValue>(input, input));
  }

  SECTION("Products must be accumulable") {
    using Value = math::Tensor<NoAccumulation, 2>;
    using Contract =
        math::Intrinsic<Op::Contract, NoAccumulation(Value, Value)>;
    STATIC_REQUIRE_FALSE(Contract::supported);
    STATIC_REQUIRE_FALSE(HasMatmul<Value>);
    STATIC_REQUIRE_FALSE(HasMatmul<math::Expr<Value>>);
    math::Expr<Value> input{Value{}};
    check_unsupported(math::make_intrinsic(Contract{{{0}, {0}}}, input, input));
  }

  SECTION("Broadcasting cannot remove axes") {
    using Source = math::Tensor<float, 1, 1>;
    using Target = math::Tensor<float, 1>;
    using Broadcast = math::Intrinsic<Op::BroadcastTo, Target(Source)>;
    STATIC_REQUIRE_FALSE(Broadcast::supported);
    math::Expr<Source> input{Source{}};
    auto expression = math::make_intrinsic(Broadcast{Target::Shape{}}, input);
    REQUIRE(intrinsic(expression).op == Op::BroadcastTo);
    check_unsupported(expression);
  }

  SECTION("Broadcasting rejects incompatible static dimensions") {
    using Source = math::Tensor<float, 1, 3>;
    using Target = math::Tensor<float, 4, 2>;
    using Broadcast = math::Intrinsic<Op::BroadcastTo, Target(Source)>;
    STATIC_REQUIRE_FALSE(Broadcast::supported);
    auto expression =
        math::make_intrinsic(Broadcast{Target::Shape{}}, Source{});
    REQUIRE(intrinsic(expression).op == Op::BroadcastTo);
    check_unsupported(expression);
  }

  SECTION("Element casts preserve inline storage") {
    using Source = math::Vec<float, 2>;
    using Target = math::Tensor<float, 2>;
    using Cast = math::Intrinsic<Op::Cast, Target(Source)>;
    STATIC_REQUIRE_FALSE(Cast::supported);
    math::Expr<Source> input{Source{{1.f, 2.f}}};
    auto converted = math::astype<double>(input);
    STATIC_REQUIRE(
        std::same_as<decltype(converted), math::Expr<math::Vec<double, 2>>>);
    REQUIRE(converted.evaluate()[1] == 2.);
    check_unsupported(math::make_intrinsic<Op::Cast, Target>(input));
  }

  SECTION("Dynamic Tensor results cannot use inline Vec storage") {
    using A = math::Matrix<float, 2, 3>;
    using B = math::Vec<float, 3>;
    using R = math::Tensor<float, math::DynExtent>;
    using Contract = math::Intrinsic<Op::Contract, R(A, B)>;
    STATIC_REQUIRE_FALSE(Contract::supported);
    auto expression = math::make_intrinsic(Contract{{{1}, {0}}}, A{}, B{});
    REQUIRE(intrinsic(expression).op == Op::Contract);
    check_unsupported(expression);
  }
}

TEST_CASE("Intrinsic shapes check attributes and changing runtime dimensions",
          "[math][intrinsics][tensor]") {
  using Source = math::Tensor<float, math::DynExtent>;
  using Target = math::Tensor<float, 2>;
  using Broadcast = math::Intrinsic<Op::BroadcastTo, Target(Source)>;
  STATIC_REQUIRE(Broadcast::supported);
  math::Param<Source> input{math::tensor<float>(Source::Shape{1}, 3.f)};
  auto expanded = math::make_intrinsic(Broadcast{Target::Shape{}}, input);
  REQUIRE(expanded.evaluate()[1] == 3.f);
  input = math::tensor<float>(Source::Shape{3}, 1.f, 2.f, 3.f);
  REQUIRE_THROWS_AS(expanded.evaluate(), std::invalid_argument);

  using Left = math::Tensor<float, math::DynExtent, 2>;
  using Right = math::Tensor<float, 2>;
  using Contract = math::Intrinsic<Op::Contract, Target(Left, Right)>;
  math::Param<Left> left{
      math::tensor<float>(Left::Shape{2}, 1.f, 2.f, 3.f, 4.f)};
  auto contraction =
      math::make_intrinsic(Contract{{{1}, {0}}}, left, Right{{1.f, 1.f}});
  REQUIRE(contraction.evaluate()[1] == 7.f);
  left = math::tensor<float>(Left::Shape{1}, 1.f, 2.f);
  REQUIRE_THROWS_WITH(contraction.evaluate(),
                      "Contraction result disagrees with its static shape");
  using StaticLeft = math::Tensor<float, 3, 2>;
  using Invalid = math::Intrinsic<Op::Contract, Target(StaticLeft, Right)>;
  REQUIRE_THROWS_WITH(Invalid({{1}, {0}}),
                      "Contraction result disagrees with its static shape");
}

TEST_CASE("Unsupported intrinsics fail before evaluating their operands",
          "[math][intrinsics]") {
  int calls = 0;
  auto input = math::apply([&] {
    ++calls;
    return UnknownValue{};
  });
  auto expression = math::make_intrinsic<Op::Sin, UnknownValue>(input);
  REQUIRE_THROWS_AS(expression.evaluate(), math::UnsupportedIntrinsic);
  REQUIRE_THROWS_WITH(expression.evaluate(), "No CPU implementation for Sin");
  REQUIRE(calls == 0);

  using Implementation = math::Intrinsic<Op::Sin, UnknownValue(UnknownValue)>;
  REQUIRE_THROWS_AS(Implementation{}(UnknownValue{}),
                    math::UnsupportedIntrinsic);
  REQUIRE(calls == 0);
}

TEST_CASE("Tracking cycles fail without disturbing existing dependencies",
          "[math][intrinsics][param]") {
  math::Param<int> fresh{3};
  REQUIRE_THROWS_AS(fresh.track(fresh), std::invalid_argument);
  REQUIRE(fresh.get() == 3);
  math::Param<int> source{2};
  math::Param<int> tracked{7};
  auto twice = source * 2;
  tracked.track(twice);
  auto dependent = tracked + 1;
  REQUIRE(dependent.evaluate() == 5);
  REQUIRE_THROWS_AS(tracked.track(dependent), std::invalid_argument);
  REQUIRE_THROWS_AS(source.track(tracked), std::invalid_argument);
  REQUIRE_THROWS_AS(tracked.track(tracked), std::invalid_argument);
  REQUIRE(tracked.get_node()->get_children()[0] == twice.get_node());
  source = 4;
  REQUIRE(dependent.evaluate() == 9);
  tracked.untrack();
  REQUIRE(tracked.get_node()->get_children().empty());
  REQUIRE(dependent.evaluate() == 8);
  tracked.track(twice);
  tracked = 12;
  source = 8;
  REQUIRE(dependent.evaluate() == 13);
}

TEST_CASE("Tracking follows live dependent edges through a shared graph",
          "[math][intrinsics][param]") {
  math::Param<int> source{2}, target{7};
  auto left = target + 1;
  auto right = target * 2;
  auto joined = left + right;
  REQUIRE_THROWS_AS(target.track(joined), std::invalid_argument);
  target.track(source);
  REQUIRE(joined.evaluate() == 7);
  source = 3;
  REQUIRE(joined.evaluate() == 10);
  REQUIRE_THROWS_AS(source.track(joined), std::invalid_argument);
  target.untrack();
  source.track(joined);
  REQUIRE(source.get() == 22);

  {
    auto temporary = target + 1;
    REQUIRE(temporary.evaluate() == 8);
  }
  math::Param<int> independent{4};
  target.track(independent);
  REQUIRE(source.get() == 13);
}

TEST_CASE("Parameter updates move their value and copy only the cached value",
          "[math][intrinsics][param]") {
  math::Param<CountedCopies> parameter;
  CountedCopies::copies = 0;
  parameter.set(CountedCopies{{1, 2, 3}});
  REQUIRE(CountedCopies::copies == 1);
  auto previous = parameter.get();
  CountedCopies::copies = 0;
  parameter = CountedCopies{{4, 5}};
  REQUIRE(CountedCopies::copies == 1);
  REQUIRE(previous.values == std::vector<int>{1, 2, 3});
  REQUIRE(parameter.get().values == std::vector<int>{4, 5});
}

TEST_CASE("Constant views do not misrepresent custom accessor values",
          "[math][intrinsics][descriptor]") {
  math::Expr<ScaledReader> value{ScaledReader{}};
  auto desc = value.get_node()->describe();
  REQUIRE(std::holds_alternative<math::TensorType>(desc.result_type.value));
  REQUIRE(std::holds_alternative<std::monostate>(
      std::get<math::ConstantDesc>(desc.node).value));
  REQUIRE(value.evaluate()[1] == 4.f);
  // A scalar descriptor specialization alone does not define an element ABI.
  math::Expr<math::Tensor<Angle, 2>> angles{math::Tensor<Angle, 2>{}};
  auto angle_type = math::type_descriptor<math::Tensor<Angle, 2>>();
  auto native_type = math::type_descriptor<math::Tensor<float, 2>>();
  REQUIRE(angle_type.cpp_type != native_type.cpp_type);
  REQUIRE(angle_type.value != native_type.value);
  REQUIRE(std::get<math::OpaqueType>(
              std::get<math::TensorType>(angle_type.value).element)
              .cpp_type == std::type_index(typeid(Angle)));
  REQUIRE(std::holds_alternative<std::monostate>(
      std::get<math::ConstantDesc>(angles.get_node()->describe().node).value));
  math::Expr<math::Tensor<float>> rank_zero{math::Tensor<float>{{3.f}}};
  auto scalar_view = std::get<math::TensorConstantView>(
      std::get<math::ConstantDesc>(rank_zero.get_node()->describe().node)
          .value);
  REQUIRE(scalar_view.logical_shape.empty());
  REQUIRE(scalar_view.physical_strides.empty());
  REQUIRE(*static_cast<const float *>(scalar_view.data) == 3.f);
}

TEST_CASE("Intrinsic attributes reject invalid axes counts and static shapes",
          "[math][intrinsics]") {
  using A = math::Tensor<float, 2, 3>;
  using B = math::Tensor<float, 3, 2>;
  using R = math::Tensor<float, 2, 2>;
  using Contract = math::Intrinsic<Op::Contract, R(A, B)>;
  REQUIRE_THROWS_AS((Contract{{{2}, {0}}}), std::invalid_argument);
  REQUIRE_THROWS_AS((Contract{{{1}, {0, 1}}}), std::invalid_argument);
  REQUIRE_THROWS_AS((Contract{{{0}, {0}}}), std::invalid_argument);
  using WrongShape =
      math::Intrinsic<Op::Contract, math::Tensor<float, 9, 2>(A, B)>;
  REQUIRE_THROWS_AS((WrongShape{{{1}, {0}}}), std::invalid_argument);
  using Build = math::Intrinsic<Op::TensorConstruct,
                                math::Tensor<float, math::DynExtent>(float)>;
  REQUIRE_THROWS_AS((Build{std::dextents<std::size_t, 1>{2}}),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(
      math::Expr<float>(std::shared_ptr<math::ComputationNode<float>>{}),
      std::invalid_argument);
  struct NullHandle {
    using value_type = float;
    std::shared_ptr<math::ComputationNode<float>> get_node() const { return {}; }
  };
  REQUIRE_THROWS_AS(math::sin(NullHandle{}), std::invalid_argument);
  REQUIRE_THROWS_AS(math::apply([](float x) { return x; }, NullHandle{}),
                    std::invalid_argument);

  constexpr auto capabilities =
      math::CapabilitySet{math::Backend::Cpu} |
      math::CapabilitySet{math::Backend::Jit, math::Backend::Cuda};
  STATIC_REQUIRE(capabilities.contains(math::Backend::Cpu));
  STATIC_REQUIRE(capabilities.contains(math::Backend::Jit));
  STATIC_REQUIRE(capabilities.contains(math::Backend::Cuda));
  STATIC_REQUIRE_FALSE(capabilities.contains(math::Backend::CuBlas));
}

TEST_CASE("Reactive factories capture mutable scalar tensor entries",
          "[math][intrinsics][tensor]") {
  math::MutableTensor<float> scalar;
  scalar[] = 3.f;
  math::Param<float> parameter{1.f};
  auto expression =
      math::tensor<float>(std::extents<std::size_t, 2>{}, parameter, scalar);
  scalar[] = 9.f;
  REQUIRE(expression.evaluate()[1] == 3.f);
  parameter = 2.f;
  REQUIRE(expression.evaluate()[0] == 2.f);
  REQUIRE(expression.evaluate()[1] == 3.f);
  REQUIRE(intrinsic(expression).op == Op::TensorConstruct);
}

TEST_CASE("Opaque invocation preserves value category and cache ownership",
          "[math][intrinsics][apply]") {
  math::Param<std::string> text{std::string("abc")};
  auto expression = math::apply(
      [](std::string &&value) {
        value += "!";
        return std::move(value);
      },
      text);
  REQUIRE(expression.evaluate() == "abc!");
  REQUIRE(text.get() == "abc");
  REQUIRE(expression.evaluate() == "abc!");
  text = std::string("next");
  REQUIRE(expression.evaluate() == "next!");
  REQUIRE(text.get() == "next");

  // Results decay, so a reference into an argument is copied before the argument dies.
  auto echoed = math::apply([](const std::string &s) -> const std::string & { return s; }, text);
  STATIC_REQUIRE(std::same_as<decltype(echoed), math::Expr<std::string>>);
  REQUIRE(echoed.evaluate() == "next");
  const std::string greeting = "hello";
  auto borrowed = math::apply([&](int) -> const std::string & { return greeting; }, math::Expr<int>{0});
  STATIC_REQUIRE(std::same_as<decltype(borrowed), math::Expr<std::string>>);
  REQUIRE(borrowed.evaluate() == "hello");
  auto constant = math::apply([](std::string value) -> const std::string { return value + "?"; }, text);
  STATIC_REQUIRE(std::same_as<decltype(constant), math::Expr<std::string>>);
  REQUIRE(constant.evaluate() == "next?");
  auto discard = [](int) {};
  STATIC_REQUIRE_FALSE(Applicable<decltype(discard), math::Expr<int>>);
}

TEST_CASE("Value casts share matching nodes and distinguish scalar from "
          "element casts",
          "[math][intrinsics][cast]") {
  math::Param<float> scalar{2};
  REQUIRE(math::cast<float>(scalar).get_node() == scalar.get_node());
  REQUIRE(math::astype<float>(scalar).get_node() == scalar.get_node());
  const auto wider = math::cast<double>(scalar);
  STATIC_REQUIRE(std::is_same_v<decltype(wider), const math::Expr<double>>);
  REQUIRE(wider.evaluate() == 2);
  scalar = 3;
  REQUIRE(wider.evaluate() == 3);

  math::Param<math::Tensor<float>> rank_zero{math::Tensor<float>{{4}}};
  auto value = math::cast<float>(rank_zero);
  auto elements = math::astype<double>(rank_zero);
  STATIC_REQUIRE(std::is_same_v<decltype(value), math::Expr<float>>);
  STATIC_REQUIRE(
      std::is_same_v<decltype(elements), math::Expr<math::Tensor<double>>>);
  REQUIRE(value.evaluate() == 4);
  auto array = math::tensor<float>({rank_zero, scalar});
  REQUIRE(array.evaluate()[0] == 4);
  REQUIRE(array.evaluate()[1] == 3);
}

TEST_CASE("Tensor construction intrinsics can return inline matrices",
          "[math][intrinsics][tensor]") {
  using Matrix = math::Matrix<double, 2, 2>;
  using Build = math::Intrinsic<Op::TensorConstruct,
                                Matrix(double, double, double, double)>;
  STATIC_REQUIRE(Build::supported);
  math::Param<double> value{2};
  auto matrix = math::construct<Matrix>(value, 0.0, 0.0, value);
  STATIC_REQUIRE(std::is_same_v<decltype(matrix), math::Expr<Matrix>>);
  STATIC_REQUIRE(std::is_same_v<decltype(math::construct<Matrix>(1, 0, 0, 1)), Matrix>);
  REQUIRE(math::construct<math::Vec<int, 2>>(3, 4)[1] == 4);
  STATIC_REQUIRE_FALSE(Constructible<math::Tensor<double, math::DynExtent>, double>);
  STATIC_REQUIRE_FALSE(Constructible<Matrix, std::string, double, double, double>);
  REQUIRE(matrix.evaluate()[0, 0] == 2);
  REQUIRE(matrix.evaluate()[1, 1] == 2);
  value = 5;
  REQUIRE(matrix.evaluate()[0, 0] == 5);
  REQUIRE(matrix.evaluate()[1, 1] == 5);
  REQUIRE(intrinsic(matrix).op == Op::TensorConstruct);
}
