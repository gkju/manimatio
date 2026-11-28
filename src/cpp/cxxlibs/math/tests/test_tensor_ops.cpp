#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <limits>
#include <mdspan>
#include <stdexcept>
#include <type_traits>
#include <utility>

import math;

using namespace math;

namespace {
struct ProceduralMatrix {
  using value_type = float;
  using Shape = std::dextents<std::size_t, 2>;
  static constexpr std::size_t rank() { return 2; }
  std::size_t extent(std::size_t axis) const { return axis == 0 ? 2 : 3; }
  float operator[](std::size_t row, std::size_t col) const {
    return static_cast<float>(10 * row + col + 1);
  }
};
// Readable, but without value_type and a shape alias nothing says what a snapshot stores.
struct UntypedMatrix {
  static constexpr std::size_t rank() { return 2; }
  std::size_t extent(std::size_t) const { return 2; }
  float operator[](std::size_t, std::size_t) const { return 1; }
};
template <typename T>
concept CanMatmulScalar = requires(const T &t) { math::matmul(t, 1.f); };
template <typename T, typename Shape>
concept CanBroadcastShape =
    requires(const T &t, const Shape &shape) { math::broadcast_to(t, shape); };
template <typename T, typename... Sizes>
concept CanBroadcastRows = requires(const T &t, Sizes... sizes) {
  math::broadcast_to<DynExtent, 3>(t, sizes...);
};
} // namespace

TEST_CASE(
    "Broadcast views share storage but mutable copies own logical elements",
    "[math][broadcast]") {
  Tensor<int, 1, 3> source{{1, 2, 3}};
  auto expanded = broadcast_to<4, 3>(source);
  STATIC_REQUIRE(std::is_same_v<decltype(expanded), Tensor<int, 4, 3>>);
  REQUIRE(expanded.size() == 12);
  REQUIRE(expanded.storage_size() == 3);
  REQUIRE(expanded.view().data_handle() == source.view().data_handle());
  REQUIRE(expanded.view().stride(0) == 0);
  REQUIRE(expanded.view().stride(1) == 1);
  REQUIRE(expanded.view().mapping().strides() ==
          std::array<std::size_t, 2>{0, 1});
  REQUIRE(expanded.view().mapping().size() == expanded.size());
  REQUIRE(expanded.view().mapping().required_span_size() == 3);
  REQUIRE_FALSE(expanded.view().is_unique());
  REQUIRE(expanded.view().is_exhaustive());
  for (std::size_t row = 0; row < 4; ++row)
    for (std::size_t col = 0; col < 3; ++col)
      REQUIRE(expanded[row, col] == source[0, col]);

  auto transposed = expanded.transpose();
  REQUIRE(transposed.size() == 12);
  REQUIRE(transposed.view().mapping().strides() ==
          std::array<std::size_t, 2>{1, 0});
  REQUIRE(transposed.view().data_handle() == source.view().data_handle());
  REQUIRE(transposed[2, 3] == 3);
  auto chained = broadcast_to<2, 3, 4>(transposed).permute<2, 0, 1>();
  REQUIRE(chained[3, 1, 2] == 3);
  REQUIRE(chained.view().data_handle() == source.view().data_handle());

  auto work = transposed.to_mutable();
  REQUIRE(work.view().is_unique());
  REQUIRE(work.size() == 12);
  work[1, 2] = 99;
  REQUIRE(work[1, 1] == 2);
  REQUIRE(transposed[1, 2] == 2);
  REQUIRE(source[0, 1] == 2);

  auto next = expanded.updated([](auto &v) { v[3, 0] = 7; });
  REQUIRE(next[3, 0] == 7);
  REQUIRE(next[0, 0] == 1);
  REQUIRE(expanded[3, 0] == 1);

  auto surviving = [] {
    Tensor<int, 1> local{{9}};
    return broadcast_to<2, 3>(local);
  }();
  REQUIRE(surviving[1, 2] == 9);
}

TEST_CASE("Broadcast validation handles dynamic empty and overflowing shapes",
          "[math][broadcast]") {
  Tensor<int, DynExtent, 3> source(1);
  auto expanded = broadcast_to<DynExtent, 3>(source, 4);
  REQUIRE(expanded.size() == 12);
  REQUIRE_THROWS_AS(
      (broadcast_to<DynExtent, 3>(Tensor<int, DynExtent, 3>(2), 4)),
      std::invalid_argument);
  REQUIRE_THROWS_AS((broadcast_to<DynExtent, 3>(source, -1)),
                    std::invalid_argument);

  Tensor<int, 1> one{{5}};
  auto empty = broadcast_to<0, 3>(one);
  REQUIRE(empty.size() == 0);
  REQUIRE(empty.view().mapping().required_span_size() == 0);
  REQUIRE(empty.view().is_unique());
  REQUIRE(empty.to_mutable().size() == 0);
  REQUIRE_THROWS_AS((broadcast_to<DynExtent, DynExtent>(
                        one, std::numeric_limits<std::size_t>::max(), 2)),
                    std::length_error);
  auto large_empty = broadcast_to<DynExtent, DynExtent>(
      one, 0, std::numeric_limits<std::size_t>::max());
  REQUIRE(large_empty.size() == 0);
}

TEST_CASE(
    "Broadcast shape overloads preserve static extents and shared storage",
    "[math][broadcast]") {
  Tensor<int, 1, 3> source{{1, 2, 3}};
  auto expected = source.broadcast_to<4, 3>();
  auto member = source.broadcast_to(std::extents<std::size_t, 4, 3>{});
  STATIC_REQUIRE(std::is_same_v<decltype(member), Tensor<int, 4, 3>>);
  REQUIRE(member.view().mapping() == expected.view().mapping());
  REQUIRE(member.view().data_handle() == source.view().data_handle());
  REQUIRE(member[3, 2] == 3);

  auto dynamic = broadcast_to(source, std::extents<int, DynExtent, 3>{4});
  STATIC_REQUIRE(std::is_same_v<decltype(dynamic), Tensor<int, DynExtent, 3>>);
  REQUIRE(dynamic.extent(0) == 4);
  REQUIRE(dynamic.view().mapping().strides() ==
          std::array<std::size_t, 2>{0, 1});
  REQUIRE(dynamic.view().data_handle() == source.view().data_handle());
  REQUIRE(dynamic[3, 2] == 3);

  auto batches = broadcast_to(source, std::dextents<int, 3>{2, 4, 3});
  STATIC_REQUIRE(std::is_same_v<decltype(batches),
                                Tensor<int, DynExtent, DynExtent, DynExtent>>);
  REQUIRE(batches.size() == 24);
  REQUIRE(batches[1, 3, 2] == 3);
  REQUIRE(batches.view().mapping().strides() ==
          std::array<std::size_t, 3>{0, 0, 1});

  auto empty = broadcast_to(source, std::extents<int, 0, 3>{});
  REQUIRE(empty.size() == 0);
  REQUIRE(empty.view().mapping().required_span_size() == 0);
  REQUIRE_THROWS_AS((broadcast_to(source, std::dextents<int, 2>{4, 2})),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(
      (broadcast_to(Tensor<int, 1>{{1}},
                    std::dextents<std::size_t, 2>{
                        std::numeric_limits<std::size_t>::max(), 2})),
      std::length_error);

  Tensor<int> scalar{{7}};
  auto scalar_copy = scalar.broadcast_to(std::extents<int>{});
  STATIC_REQUIRE(std::is_same_v<decltype(scalar_copy), Tensor<int>>);
  REQUIRE(scalar_copy[] == 7);
  REQUIRE(scalar_copy.view().data_handle() == scalar.view().data_handle());

  STATIC_REQUIRE(
      CanBroadcastShape<decltype(source), std::extents<int, DynExtent, 3>>);
  STATIC_REQUIRE_FALSE(
      CanBroadcastShape<decltype(source), std::extents<int, 3>>);
  STATIC_REQUIRE(CanBroadcastRows<decltype(source), int>);
  STATIC_REQUIRE_FALSE(CanBroadcastRows<decltype(source)>);
  STATIC_REQUIRE_FALSE(CanBroadcastRows<decltype(source), int, int>);
}

TEST_CASE("Broadcast expressions capture shape values and revalidate updates",
          "[math][broadcast][expr]") {
  using Value = Tensor<float, DynExtent, 3>;
  auto initial = tensor<float>(Value::Shape{1}, 1, 2, 3);
  Param<Value> source{initial};
  int evaluations = 0;
  auto counted = math::apply(
      [&](const Value &value) {
        ++evaluations;
        return value;
      },
      source);
  using Target = std::extents<int, DynExtent, 3>;
  Target shape{4};
  auto expression = broadcast_to(counted, shape);
  auto shorthand = broadcast_to<DynExtent, 3>(counted, 4);
  auto from_param = broadcast_to(source, shape);
  STATIC_REQUIRE(std::is_same_v<decltype(expression), Expr<Value>>);
  STATIC_REQUIRE(std::is_same_v<decltype(shorthand), Expr<Value>>);
  STATIC_REQUIRE(std::is_same_v<decltype(from_param), Expr<Value>>);
  REQUIRE(evaluations == 0);

  shape = Target{8}; // The graph owns the original shape value.
  auto snapshot = expression.evaluate();
  REQUIRE(snapshot.extent(0) == 4);
  REQUIRE(snapshot[3, 2] == 3.f);
  REQUIRE(snapshot.view().data_handle() == initial.view().data_handle());
  REQUIRE(shorthand.evaluate().extent(0) == 4);
  REQUIRE(from_param.evaluate().extent(0) == 4);
  REQUIRE(evaluations == 1);

  source = tensor<float>(Value::Shape{1}, 4, 5, 6);
  REQUIRE(expression.evaluate()[3, 2] == 6.f);
  REQUIRE(shorthand.evaluate()[3, 2] == 6.f);
  REQUIRE(snapshot[3, 2] == 3.f);
  REQUIRE(evaluations == 2);

  source = Value{2};
  REQUIRE_THROWS_AS(expression.evaluate(), std::invalid_argument);
  REQUIRE_THROWS_AS(shorthand.evaluate(), std::invalid_argument);
  source = Value{4};
  auto recovered = expression.evaluate();
  REQUIRE(recovered.extent(0) == 4);
  REQUIRE(recovered.view().is_unique());
  REQUIRE(recovered[3, 2] == 0.f);

  STATIC_REQUIRE_FALSE(CanBroadcastShape<Param<Value>, std::extents<int, 3>>);
  STATIC_REQUIRE_FALSE(CanBroadcastRows<Param<Value>>);
  STATIC_REQUIRE_FALSE(CanBroadcastRows<Param<Value>, int, int>);
}

TEST_CASE("Only rank zero tensors convert to scalars", "[math][tensor]") {
  STATIC_REQUIRE(std::is_convertible_v<Tensor<float>, float>);
  STATIC_REQUIRE(std::is_convertible_v<MutableTensor<float>, float>);
  STATIC_REQUIRE_FALSE(std::is_convertible_v<Tensor<float, 1>, float>);
  STATIC_REQUIRE_FALSE(std::is_convertible_v<Tensor<float, 1, 1>, float>);
  STATIC_REQUIRE_FALSE(std::is_convertible_v<MutableTensor<float, 1>, float>);
  STATIC_REQUIRE_FALSE(std::is_convertible_v<Expr<Tensor<float>>, float>);
  STATIC_REQUIRE_FALSE(std::is_convertible_v<Param<Tensor<float>>, bool>);
  MutableTensor<float> work;
  work[] = 4.f;
  float copy = work;
  work[] = 8.f;
  REQUIRE(copy == 4.f);
  auto scalar = std::move(work).freeze();
  REQUIRE(scalar.size() == 1);
  REQUIRE(scalar == 8.f);
  REQUIRE(static_cast<float>(scalar) == 8.f);
  auto expanded = broadcast_to<2, 3>(scalar);
  REQUIRE(expanded.size() == 6);
  REQUIRE(expanded[1, 2] == 8.f);
  REQUIRE(expanded.view().mapping().required_span_size() == 1);
  auto shifted = scalar + 1.f;
  STATIC_REQUIRE(std::is_same_v<decltype(shifted), Tensor<float>>);
  REQUIRE(shifted[] == 9.f);
  Param<Tensor<float>> parameter{scalar};
  auto expression = parameter + 2.f;
  STATIC_REQUIRE(std::is_same_v<decltype(expression), Expr<Tensor<float>>>);
  REQUIRE(expression.evaluate()[] == 10.f);
}

TEST_CASE("Immutable tensor mappings require complete physical span coverage",
          "[math][tensor][layout]") {
  using Shape = std::extents<std::size_t, 3, 2>;
  using Mapping = math::tensor_layout::mapping<Shape>;
  STATIC_REQUIRE(Mapping::is_always_exhaustive());
  Mapping dense{Shape{}, {2, 1}};
  REQUIRE(dense.size() == 6);
  REQUIRE(dense.required_span_size() == 6);
  REQUIRE(dense.is_unique());
  REQUIRE(dense.is_exhaustive());
  REQUIRE(Mapping{} == dense);

  Mapping repeated{Shape{}, {0, 1}};
  REQUIRE(repeated.size() == 6);
  REQUIRE(repeated.required_span_size() == 2);
  REQUIRE_FALSE(repeated.is_unique());
  REQUIRE(repeated.is_exhaustive());

  // Full coverage permits overlapping nonzero strides too.
  Mapping overlapping{Shape{}, {1, 1}};
  REQUIRE(overlapping.required_span_size() == 4);
  REQUIRE_FALSE(overlapping.is_unique());
  REQUIRE(overlapping.is_exhaustive());

  REQUIRE_THROWS_AS((Mapping{Shape{}, {4, 1}}), std::invalid_argument);
  REQUIRE_THROWS_AS((Mapping{Shape{}, {0, 2}}), std::invalid_argument);

  // Conversion from a valid std::layout_stride must enforce the same invariant.
  std::layout_stride::mapping<Shape> transposed{
      Shape{}, std::array<std::size_t, 2>{1, 3}};
  Mapping converted{transposed};
  REQUIRE(converted.strides() == transposed.strides());
  REQUIRE(converted.required_span_size() == 6);
  REQUIRE(converted.is_unique());
  REQUIRE(converted.is_exhaustive());
  std::layout_stride::mapping<Shape> padded{Shape{},
                                            std::array<std::size_t, 2>{4, 1}};
  REQUIRE_THROWS_AS(Mapping{padded}, std::invalid_argument);
}

TEST_CASE("Exhaustive mappings handle empty scalar and singleton axes",
          "[math][tensor][layout]") {
  using Empty = std::extents<std::size_t, 0, 3>;
  math::tensor_layout::mapping<Empty> empty{Empty{}, {8, 2}};
  REQUIRE(empty.size() == 0);
  REQUIRE(empty.required_span_size() == 0);
  REQUIRE(empty.is_unique());
  REQUIRE(empty.is_exhaustive());

  math::tensor_layout::mapping<std::extents<std::size_t>> scalar;
  REQUIRE(scalar.size() == 1);
  REQUIRE(scalar.required_span_size() == 1);
  REQUIRE(scalar.is_unique());
  REQUIRE(scalar.is_exhaustive());

  using Singleton = std::extents<std::size_t, 1, 3>;
  math::tensor_layout::mapping<Singleton> singleton{Singleton{}, {99, 1}};
  REQUIRE(singleton.size() == 3);
  REQUIRE(singleton.required_span_size() == 3);
  REQUIRE(singleton.is_unique());
  REQUIRE(singleton.is_exhaustive());
}

TEST_CASE("Elementwise operators broadcast and preserve promoted shapes",
          "[math][tensor_ops]") {
  Tensor<int, 2, 1> a{{2, 4}};
  Tensor<double, 3> b{{0.5, 1.5, 2.5}};
  auto sum = a + b;
  STATIC_REQUIRE(std::is_same_v<decltype(sum), Tensor<double, 2, 3>>);
  REQUIRE(sum[0, 2] == 4.5);
  REQUIRE(sum[1, 0] == 4.5);
  auto reverse = 10.0 - sum;
  REQUIRE(reverse[1, 2] == 3.5);
  REQUIRE((a * 3)[1, 0] == 12);
  REQUIRE((8 / a)[1, 0] == 2);
  REQUIRE((-a)[0, 0] == -2);
  auto integers = tensor<int>({3, 5}) / 2;
  STATIC_REQUIRE(std::is_same_v<decltype(integers), Tensor<int, 2>>);
  REQUIRE(integers[0] == 1);

  auto transposed = sum.transpose();
  auto scaled = transposed * tensor<double>({10, 100});
  REQUIRE(scaled[2, 0] == 45);
  REQUIRE(scaled[2, 1] == 650);

  Tensor<float, DynExtent, 1> dynamic(2);
  auto inferred = dynamic + b;
  STATIC_REQUIRE(
      std::is_same_v<decltype(inferred), Tensor<double, DynExtent, 3>>);
  REQUIRE(inferred.extent(0) == 2);
  REQUIRE_THROWS_AS((Tensor<int, DynExtent>(2) + Tensor<int, DynExtent>(3)),
                    std::invalid_argument);
  auto empty = Tensor<int, 0, 3>{} + Tensor<int, 1, 3>{};
  REQUIRE(empty.size() == 0);
  REQUIRE((empty + 2).size() == 0);
}

TEST_CASE("Elementwise functions agree with scalar math",
          "[math][tensor_ops]") {
  auto input = tensor<double>({0.25, 0.5});
  auto check = [&](auto operation, auto scalar) {
    auto result = operation(input);
    Param<decltype(input)> parameter{input};
    auto graph = operation(parameter);
    auto first = graph.evaluate();
    parameter = input * 0.5;
    auto updated = graph.evaluate();
    for (std::size_t i = 0; i < 2; ++i) {
      REQUIRE(result[i] == Catch::Approx(scalar(input[i])));
      REQUIRE(first[i] == Catch::Approx(scalar(input[i])));
      REQUIRE(updated[i] == Catch::Approx(scalar(input[i] * 0.5)));
    }
  };
  check([](const auto &x) { return math::sin(x); },
        [](double x) { return std::sin(x); });
  check([](const auto &x) { return math::cos(x); },
        [](double x) { return std::cos(x); });
  check([](const auto &x) { return math::tan(x); },
        [](double x) { return std::tan(x); });
  check([](const auto &x) { return math::asin(x); },
        [](double x) { return std::asin(x); });
  check([](const auto &x) { return math::acos(x); },
        [](double x) { return std::acos(x); });
  check([](const auto &x) { return math::atan(x); },
        [](double x) { return std::atan(x); });
  check([](const auto &x) { return math::exp(x); },
        [](double x) { return std::exp(x); });
  check([](const auto &x) { return math::log(x); },
        [](double x) { return std::log(x); });
  check([](const auto &x) { return math::sqrt(x); },
        [](double x) { return std::sqrt(x); });
  check([](const auto &x) { return math::abs(x); },
        [](double x) { return std::abs(x); });
  REQUIRE(math::abs(-input)[1] == 0.5);
  REQUIRE(math::pow(input, 2)[1] == 0.25);
  REQUIRE(math::atan2(1.0, input)[0] == Catch::Approx(std::atan2(1.0, 0.25)));
  REQUIRE(math::hypot(input, 1.0)[0] == Catch::Approx(std::hypot(0.25, 1.0)));
  REQUIRE(math::min(input, 0.3f)[1] == Catch::Approx(0.3));
  REQUIRE(math::max(0.3f, input)[0] == Catch::Approx(0.3));
  auto roots = math::sqrt(tensor<int>({4, 9}));
  STATIC_REQUIRE(std::is_same_v<decltype(roots), Tensor<double, 2>>);
  REQUIRE(roots[1] == 3.0);
}

TEST_CASE("Compact vectors and matrices retain compact operation results",
          "[math][small][tensor_ops]") {
  Matrix<int, 2, 3> a{{1, 2, 3, 4, 5, 6}};
  Matrix<double, 3, 2> b{{1, 2, 3, 4, 5, 6}};
  auto product = matmul(a, b);
  STATIC_REQUIRE(std::is_same_v<decltype(product), Matrix<double, 2, 2>>);
  STATIC_REQUIRE(sizeof(product) == 4 * sizeof(double));
  REQUIRE(product[0, 0] == 22);
  REQUIRE(product[1, 1] == 64);
  Vec<int, 3> v{{1, 2, 3}};
  auto image = matmul(a, v);
  STATIC_REQUIRE(std::is_same_v<decltype(image), Vec<int, 2>>);
  REQUIRE(image[0] == 14);
  REQUIRE(image[1] == 32);
  auto row = matmul(Vec<int, 2>{{1, 2}}, a);
  STATIC_REQUIRE(std::is_same_v<decltype(row), Vec<int, 3>>);
  REQUIRE(row[0] == 9);
  REQUIRE(row[2] == 15);
  STATIC_REQUIRE(std::is_same_v<decltype(matmul(v, v)), int>);
  REQUIRE(matmul(v, v) == 14);
  auto scaled = v * 2.0;
  STATIC_REQUIRE(std::is_same_v<decltype(scaled), Vec<double, 3>>);
  REQUIRE(scaled[2] == 6);
  auto plus_row = a + v;
  STATIC_REQUIRE(std::is_same_v<decltype(plus_row), Matrix<int, 2, 3>>);
  REQUIRE(plus_row[1, 2] == 9);
  auto mixed = matmul(a, tensor<int>({1, 2, 3}));
  STATIC_REQUIRE(std::is_same_v<decltype(mixed), Tensor<int, 2>>);
  REQUIRE(mixed[1] == 32);
  STATIC_REQUIRE_FALSE(CanMatmulScalar<decltype(a)>);
}

TEST_CASE("Matmul accepts mdspan and procedural readers", "[math][matmul]") {
  STATIC_REQUIRE(TensorLike<ProceduralMatrix>);
  STATIC_REQUIRE_FALSE(TensorLike<UntypedMatrix>);
  STATIC_REQUIRE_FALSE(TensorLike<float>);
  double memory[]{1, 2, 3, 4, 5, 6};
  auto view = std::mdspan<double, std::extents<std::size_t, 3, 2>>{memory};
  auto result = matmul(ProceduralMatrix{}, view);
  STATIC_REQUIRE(
      std::is_same_v<decltype(result), Tensor<double, DynExtent, 2>>);
  REQUIRE(result.extent(0) == 2);
  REQUIRE(result[0, 0] == 22);
  REQUIRE(result[0, 1] == 28);
  REQUIRE(result[1, 0] == 112);
  REQUIRE(result[1, 1] == 148);

  auto input = tensor<int>({{1, 4}, {2, 5}, {3, 6}}).transpose();
  auto strided = input.view();
  auto other = matmul(strided, view);
  REQUIRE(other[1, 1] == 64);
}

TEST_CASE("Matmul broadcasts batches and reads permuted or repeated inputs",
          "[math][matmul]") {
  MutableTensor<int, 2, 1, 2, 3> a;
  MutableTensor<int, 1, 4, 3, 2> b;
  for (std::size_t batch = 0; batch < 2; ++batch)
    for (std::size_t i = 0; i < 2; ++i)
      for (std::size_t k = 0; k < 3; ++k)
        a[batch, 0, i, k] = 1 + batch + 2 * i + k;
  for (std::size_t batch = 0; batch < 4; ++batch)
    for (std::size_t k = 0; k < 3; ++k)
      for (std::size_t j = 0; j < 2; ++j)
        b[0, batch, k, j] = 1 + 2 * batch + k + j;
  auto result = matmul(a, b);
  STATIC_REQUIRE(std::is_same_v<decltype(result), Tensor<int, 2, 4, 2, 2>>);
  for (std::size_t x = 0; x < 2; ++x)
    for (std::size_t y = 0; y < 4; ++y)
      for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 2; ++j) {
          int expected = 0;
          for (std::size_t k = 0; k < 3; ++k)
            expected += a[x, 0, i, k] * b[0, y, k, j];
          REQUIRE(result[x, y, i, j] == expected);
        }
  auto left = tensor<int>({{1, 2}, {3, 4}, {5, 6}}).transpose();
  auto repeated = broadcast_to<3, 2, 3>(left);
  auto vectors = matmul(repeated, Vec<int, 3>{{1, 2, 3}});
  REQUIRE(vectors[2, 0] == 22);
  REQUIRE(vectors[2, 1] == 28);
  auto right_vectors = matmul(Vec<int, 2>{{1, 2}}, repeated);
  REQUIRE(right_vectors[2, 2] == 17);
}

TEST_CASE("Matmul validates runtime shapes and empty contractions",
          "[math][matmul]") {
  using Dynamic = Tensor<float, DynExtent, DynExtent>;
  REQUIRE_THROWS_AS(matmul(Dynamic(2, 3), Dynamic(4, 2)),
                    std::invalid_argument);
  using Batch = Tensor<float, DynExtent, 2, 2>;
  REQUIRE_THROWS_AS(matmul(Batch(2), Batch(3)), std::invalid_argument);
  auto zero = matmul(Tensor<int, 2, 0>{}, Tensor<int, 0, 3>{});
  REQUIRE(zero.size() == 6);
  REQUIRE(zero[1, 2] == 0);
  REQUIRE(matmul(Vec<int, 0>{}, Vec<int, 0>{}) == 0);
  REQUIRE(matmul(Tensor<int, 0, 2, 3>{}, Tensor<int, 3, 4>{}).size() == 0);
}

TEST_CASE(
    "Contraction supports reordered axes outer products and full reductions",
    "[math][contract]") {
  MutableTensor<int, 2, 3, 4> a;
  MutableTensor<int, 4, 5, 2> b;
  for (std::size_t i = 0; i < 2; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      for (std::size_t k = 0; k < 4; ++k)
        a[i, j, k] = 1 + i + j + k;
  for (std::size_t k = 0; k < 4; ++k)
    for (std::size_t j = 0; j < 5; ++j)
      for (std::size_t i = 0; i < 2; ++i)
        b[k, j, i] = 1 + i + 2 * j + k;
  auto result = contract<axes<2, 0>, axes<0, 2>>(a, b);
  STATIC_REQUIRE(std::is_same_v<decltype(result), Tensor<int, 3, 5>>);
  for (std::size_t x = 0; x < 3; ++x)
    for (std::size_t y = 0; y < 5; ++y) {
      int expected = 0;
      for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t k = 0; k < 4; ++k)
          expected += a[i, x, k] * b[k, y, i];
      REQUIRE(result[x, y] == expected);
    }
  auto outer =
      contract<axes<>, axes<>>(Vec<int, 2>{{2, 3}}, Vec<int, 3>{{4, 5, 6}});
  STATIC_REQUIRE(std::is_same_v<decltype(outer), Matrix<int, 2, 3>>);
  REQUIRE(outer[1, 2] == 18);
  auto matrix = tensor<int>({{1, 2}, {3, 4}});
  auto full = contract<axes<0, 1>, axes<0, 1>>(matrix, matrix);
  STATIC_REQUIRE(std::is_same_v<decltype(full), int>);
  REQUIRE(full == 30);
  auto transposed = matrix.transpose();
  REQUIRE((contract<axes<0, 1>, axes<0, 1>>(matrix, transposed)) == 29);
  auto zero =
      contract<axes<1>, axes<0>>(Tensor<int, 2, 0>{}, Tensor<int, 0, 3>{});
  REQUIRE(zero[1, 2] == 0);
  REQUIRE_THROWS_AS((contract<axes<0>, axes<0>>(Tensor<int, DynExtent>(2),
                                                Tensor<int, DynExtent>(3))),
                    std::invalid_argument);
}

TEST_CASE("Factories infer shapes and track reactive entries without "
          "evaluating early",
          "[math][factory][expr]") {
  auto literal = tensor<float>({{1, 2}, {3, 4}});
  STATIC_REQUIRE(std::is_same_v<decltype(literal), Tensor<float, 2, 2>>);
  REQUIRE(literal[1, 0] == 3);
  auto singleton = tensor<float>({{1}});
  STATIC_REQUIRE(std::is_same_v<decltype(singleton), Tensor<float, 1, 1>>);
  REQUIRE(singleton[0, 0] == 1.f);
  Param<float> t{2.f};
  int calls = 0;
  auto counted = math::apply(
      [&](float value) {
        ++calls;
        return value;
      },
      t);
  auto expression = tensor<float>({{counted, 0}, {1, t}});
  STATIC_REQUIRE(
      std::is_same_v<decltype(expression), Expr<Tensor<float, 2, 2>>>);
  REQUIRE(calls == 0);
  auto first = expression.evaluate();
  REQUIRE(calls == 1);
  REQUIRE(first[0, 0] == 2);
  REQUIRE(first[1, 1] == 2);
  auto cached = expression.evaluate();
  REQUIRE(cached.view().data_handle() == first.view().data_handle());
  REQUIRE(calls == 1);
  t = 5.f;
  auto second = expression.evaluate();
  REQUIRE(calls == 2);
  REQUIRE(second[0, 0] == 5);
  REQUIRE(second[1, 1] == 5);
  REQUIRE(first[0, 0] == 2);

  Param<double> wide{3.5};
  auto converted = tensor<float>({wide, 1});
  STATIC_REQUIRE(std::is_same_v<decltype(converted), Expr<Tensor<float, 2>>>);
  REQUIRE(converted.evaluate()[0] == 3.5f);
  wide = 7.25;
  REQUIRE(converted.evaluate()[0] == 7.25f);

  auto volume = tensor<float>(std::extents<std::size_t, 2, 1, 2>{}, t, 1, 2, 3);
  STATIC_REQUIRE(
      std::is_same_v<decltype(volume), Expr<Tensor<float, 2, 1, 2>>>);
  REQUIRE(volume.evaluate()[0, 0, 0] == 5);
  auto dynamic = tensor<int>(std::dextents<std::size_t, 2>{2, 2}, 1, 2, 3, 4);
  REQUIRE(dynamic[1, 1] == 4);
  REQUIRE_THROWS_AS(tensor<int>(std::dextents<std::size_t, 2>{2, 3}, 1, 2),
                    std::invalid_argument);
  REQUIRE(tensor<int>(std::extents<std::size_t, 0, 3>{}).size() == 0);
}

TEST_CASE("Array factories infer every dimension and copy literal entries",
          "[math][factory]") {
  int entries[2][1][3]{{{1, 2, 3}}, {{4, 5, 6}}};
  auto volume = tensor<float>(entries);
  STATIC_REQUIRE(std::is_same_v<decltype(volume), Tensor<float, 2, 1, 3>>);
  for (std::size_t i = 0; i < 2; ++i)
    for (std::size_t j = 0; j < 3; ++j)
      REQUIRE(volume[i, 0, j] == entries[i][0][j]);
  entries[1][0][2] = 99;
  REQUIRE(volume[1, 0, 2] == 6.f);

  using Hypercube = int[1][2][1][3];
  auto higher = tensor<double>(Hypercube{{{{1, 2, 3}}, {{4, 5, 6}}}});
  STATIC_REQUIRE(std::is_same_v<decltype(higher), Tensor<double, 1, 2, 1, 3>>);
  REQUIRE(higher[0, 0, 0, 2] == 3.0);
  REQUIRE(higher[0, 1, 0, 0] == 4.0);
  REQUIRE(higher[0, 1, 0, 2] == 6.0);
}

TEST_CASE("Large eager arrays copy and convert without element template packs",
          "[math][factory]") {
  float values[64][64]{};
  for (std::size_t row = 0; row < 64; ++row)
    for (std::size_t col = 0; col < 64; ++col)
      values[row][col] = static_cast<float>(100 * row + col) + 0.5f;

  auto copied = tensor<float>(values);
  auto converted = tensor<int>(values);
  STATIC_REQUIRE(std::is_same_v<decltype(copied), Tensor<float, 64, 64>>);
  STATIC_REQUIRE(std::is_same_v<decltype(converted), Tensor<int, 64, 64>>);
  for (std::size_t row = 0; row < 64; ++row)
    for (std::size_t col = 0; col < 64; ++col) {
      REQUIRE(copied[row, col] == values[row][col]);
      REQUIRE(converted[row, col] == static_cast<int>(values[row][col]));
    }
  values[63][63] = -1.f;
  REQUIRE(copied[63, 63] == 6363.5f);
  REQUIRE(converted[63, 63] == 6363);
}

TEST_CASE("Arbitrary rank expression arrays retain reactive dependencies",
          "[math][factory][expr]") {
  Param<double> t{2.5};
  int calls = 0;
  auto counted = math::apply(
      [&](double value) {
        ++calls;
        return value * 2;
      },
      t);
  auto expression = [&] {
    const Expr<double> entries[2][1][2][2]{{{{counted, 0}, {1, t}}},
                                           {{{t, 2}, {3, counted}}}};
    return tensor<float>(entries);
  }();
  STATIC_REQUIRE(
      std::is_same_v<decltype(expression), Expr<Tensor<float, 2, 1, 2, 2>>>);
  REQUIRE(calls == 0);
  auto first = expression.evaluate();
  REQUIRE(calls == 1);
  REQUIRE(first[0, 0, 0, 0] == 5.f);
  REQUIRE(first[0, 0, 0, 1] == 0.f);
  REQUIRE(first[0, 0, 1, 0] == 1.f);
  REQUIRE(first[0, 0, 1, 1] == 2.5f);
  REQUIRE(first[1, 0, 0, 0] == 2.5f);
  REQUIRE(first[1, 0, 0, 1] == 2.f);
  REQUIRE(first[1, 0, 1, 0] == 3.f);
  REQUIRE(first[1, 0, 1, 1] == 5.f);
  auto cached = expression.evaluate();
  REQUIRE(cached.view().data_handle() == first.view().data_handle());
  REQUIRE(calls == 1);

  t = 4.25;
  auto next = expression.evaluate();
  REQUIRE(calls == 2);
  REQUIRE(next[0, 0, 0, 0] == 8.5f);
  REQUIRE(next[0, 0, 1, 1] == 4.25f);
  REQUIRE(next[1, 0, 0, 0] == 4.25f);
  REQUIRE(next[1, 0, 1, 1] == 8.5f);
  REQUIRE(first[0, 0, 0, 0] == 5.f);
}

TEST_CASE("Tensor expression operators and functions lift eager semantics",
          "[math][tensor_ops][expr]") {
  Param<float> t{0.5f};
  auto a = tensor<float>({{t, 0}, {1, t}});
  auto b = tensor<float>({{2, 3}, {4, 5}});
  auto composed = math::sin(a) + b * t;
  REQUIRE(composed.evaluate()[0, 0] == Catch::Approx(std::sin(0.5f) + 1.f));
  REQUIRE((t + a).evaluate()[1, 0] == 1.5f);
  REQUIRE((a + t).evaluate()[1, 0] == 1.5f);
  REQUIRE((a - t).evaluate()[0, 1] == -0.5f);
  REQUIRE((t - a).evaluate()[1, 0] == -0.5f);
  REQUIRE((2.f - a).evaluate()[1, 0] == 1.f);
  REQUIRE((a * t).evaluate()[1, 0] == 0.5f);
  REQUIRE((a / t).evaluate()[1, 0] == 2.f);
  REQUIRE((t / (a + 1.f)).evaluate()[1, 0] == 0.25f);
  REQUIRE((-a).evaluate()[1, 0] == -1.f);
  REQUIRE(math::pow(a, 2.f).evaluate()[0, 0] == 0.25f);
  REQUIRE(math::atan2(t, a + 1.f).evaluate()[1, 0] ==
          Catch::Approx(std::atan2(0.5f, 2.f)));
  REQUIRE(math::min(a, 0.25).evaluate()[0, 0] == 0.25);
  REQUIRE(math::max(0.75, a).evaluate()[0, 0] == 0.75);

  auto expanded = broadcast_to<3, 2, 2>(a);
  REQUIRE(expanded.evaluate()[2, 0, 0] == 0.5f);
  t = 2.f;
  REQUIRE(composed.evaluate()[0, 0] == Catch::Approx(std::sin(2.f) + 4.f));
  REQUIRE(expanded.evaluate()[2, 0, 0] == 2.f);
}

TEST_CASE("Lazy products preserve snapshots and revalidate changing shapes",
          "[math][matmul][expr]") {
  Param<Matrix<float, 2, 2>> identity{Matrix<float, 2, 2>{{1, 0, 0, 1}}};
  float memory[]{1, 2, 3, 4};
  auto borrowed = std::mdspan<float, std::extents<std::size_t, 2, 2>>{memory};
  auto product = matmul(identity, borrowed);
  memory[0] = 99;
  REQUIRE(product.evaluate()[0, 0] == 1);
  identity = Matrix<float, 2, 2>{{2, 0, 0, 2}};
  REQUIRE(product.evaluate()[0, 0] == 2);

  Param<float> scale{2.f};
  MutableTensor<float, 2> mutable_value{{3.f, 4.f}};
  auto scaled = scale * mutable_value;
  mutable_value[0] = 100;
  REQUIRE(scaled.evaluate()[0] == 6);
  scale = 3.f;
  REQUIRE(scaled.evaluate()[0] == 9);

  Param<Vec<float, 2>> vector{Vec<float, 2>{{1, 2}}};
  auto dot = matmul(vector, vector);
  auto full = contract<axes<0>, axes<0>>(vector, vector);
  STATIC_REQUIRE(std::is_same_v<decltype(dot), Expr<float>>);
  REQUIRE(dot.evaluate() == 5);
  vector = Vec<float, 2>{{3, 4}};
  REQUIRE(dot.evaluate() == 25);
  REQUIRE(full.evaluate() == 25);
  auto compact = matmul(identity, vector);
  STATIC_REQUIRE(std::is_same_v<decltype(compact), Expr<Vec<float, 2>>>);
  REQUIRE(compact.evaluate()[0] == 6);

  using Dynamic = Tensor<float, DynExtent, DynExtent>;
  Param<Dynamic> changing{tensor<float>(typename Dynamic::Shape{1, 2}, 1, 2)};
  auto graph = matmul(changing, tensor<float>({{1}, {2}}));
  auto first = graph.evaluate();
  REQUIRE(first[0, 0] == 5);
  changing = Dynamic(2, 3);
  REQUIRE_THROWS_AS(graph.evaluate(), std::invalid_argument);
  changing = tensor<float>(typename Dynamic::Shape{2, 2}, 2, 3, 4, 5);
  auto next = graph.evaluate();
  REQUIRE(next.extent(0) == 2);
  REQUIRE(next[1, 0] == 14);
  REQUIRE(first[0, 0] == 5);
}
