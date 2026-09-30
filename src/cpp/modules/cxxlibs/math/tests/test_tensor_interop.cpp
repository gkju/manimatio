#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <mdspan>
#include <memory>
#include <string>
#include <type_traits>

import math;

// No using-directive here: tensor and view operations must work through ADL.
namespace {
struct IntRankMatrix {
  static constexpr int rank() { return 2; }
  int extent(std::size_t) const { return 2; }
  double operator[](std::size_t row, std::size_t col) const {
    return row == col ? 2.0 : 0.0;
  }
};

// Copies still borrow the float; snapshotting must invoke the conversion.
struct BorrowedFloat {
  const float *value{};
  operator float() const { return *value; }
};

struct BorrowingAccessor {
  using offset_policy = BorrowingAccessor;
  using element_type = const float;
  using reference = BorrowedFloat;
  using data_handle_type = const float *;

  reference access(data_handle_type data, std::size_t i) const {
    return {data + i};
  }
  data_handle_type offset(data_handle_type data, std::size_t i) const {
    return data + i;
  }
};

struct ProxyReader {
  const float *data;
  using element_type = const float;
  static constexpr std::size_t rank() { return 1; }
  std::size_t extent(std::size_t) const { return 2; }
  BorrowedFloat operator[](std::size_t i) const { return {data + i}; }
};

template <typename A, typename B>
concept Addable = requires(const A &a, const B &b) { a + b; };
template <typename A, typename B>
concept Multipliable = requires(const A &a, const B &b) { a * b; };
template <typename A, typename B>
concept AddAssignable = requires(A &a, const B &b) { a += b; };
} // namespace

TEST_CASE("Readers normalize non-size_t extents and rank types",
          "[math][tensor_ops][interop]") {
  double values[]{1, 2, 3, 4};
  std::mdspan<double, std::dextents<int, 2>> view{values, 2, 2};
  // Foreign mdspans have no math types for ADL; opt into math's operators.
  using math::operator-;
  auto negative = -view;
  STATIC_REQUIRE(
      std::same_as<decltype(negative),
                   math::Tensor<double, math::DynExtent, math::DynExtent>>);
  REQUIRE(negative[1, 0] == -3);
  auto sine = math::sin(view);
  REQUIRE(sine[0, 0] == Catch::Approx(std::sin(1.0)));
  math::Param<double> scale{2};
  auto expression = view * scale;
  values[0] = 99;
  REQUIRE(expression.evaluate()[0, 0] == 2);
  scale = 3;
  REQUIRE(expression.evaluate()[0, 0] == 3);

  auto matrix = math::tensor<double>({{1, 2}, {3, 4}});
  auto left = math::matmul(IntRankMatrix{}, matrix);
  auto right = math::matmul(matrix, IntRankMatrix{});
  REQUIRE(left[0, 1] == 4);
  REQUIRE(left[1, 0] == 6);
  REQUIRE(right[0, 1] == 4);
  REQUIRE(right[1, 0] == 6);
}

TEST_CASE("Invalid scalar partners fail tensor operator constraints",
          "[math][tensor_ops][interop]") {
  STATIC_REQUIRE_FALSE(Addable<math::Vec<float, 2>, std::string>);
  STATIC_REQUIRE_FALSE(Addable<std::string, math::Tensor<float, 2>>);
  STATIC_REQUIRE_FALSE(Multipliable<math::Tensor<float, 2>, std::string>);
  STATIC_REQUIRE_FALSE(
      Addable<math::Param<math::Tensor<float, 2>>, std::string>);
  STATIC_REQUIRE(Addable<math::Vec<float, 2>, float>);
  STATIC_REQUIRE(Multipliable<math::Tensor<float, 2>, math::Param<double>>);
}

TEST_CASE("Lazy reader snapshots materialize borrowing proxies",
          "[math][tensor_ops][interop][expression]") {
  auto values = std::make_unique<float[]>(2);
  values[0] = 3.f;
  values[1] = 5.f;
  auto check_snapshot = [&](const auto &reader) {
    math::Param<float> scale{2.f};
    auto expression = reader * scale;
    values[0] = 99.f;
    REQUIRE(expression.evaluate()[0] == 6.f);
    REQUIRE(expression.evaluate()[1] == 10.f);
    values[1] = 77.f;
    scale = 3.f;
    REQUIRE(expression.evaluate()[0] == 9.f);
    REQUIRE(expression.evaluate()[1] == 15.f);

    values.reset();
    scale = 4.f;
    REQUIRE(expression.evaluate()[0] == 12.f);
    REQUIRE(expression.evaluate()[1] == 20.f);
  };

  SECTION("mdspan exposes a value_type") {
    using View = std::mdspan<const float, std::extents<std::size_t, 2>,
                             std::layout_right, BorrowingAccessor>;
    check_snapshot(View{values.get()});
  }
  SECTION("custom readers can declare just element_type") {
    check_snapshot(ProxyReader{values.get()});
  }
}

TEST_CASE("Brace factories convert ordinary scalar entries eagerly",
          "[math][factory][interop]") {
  int n = 3;
  auto vector = math::tensor<float>({n, 1});
  auto matrix = math::tensor<float>({{n, 1}, {2, n}});
  STATIC_REQUIRE(std::same_as<decltype(vector), math::Tensor<float, 2>>);
  STATIC_REQUIRE(std::same_as<decltype(matrix), math::Tensor<float, 2, 2>>);
  REQUIRE(vector[0] == 3.f);
  REQUIRE(matrix[1, 1] == 3.f);

  math::Tensor<float> scalar{{4.f}};
  auto combined = math::tensor<float>({scalar, 1});
  STATIC_REQUIRE(std::same_as<decltype(combined), math::Tensor<float, 2>>);
  REQUIRE(combined[0] == 4.f);
  math::Param<float> parameter{2};
  auto reactive = math::tensor<float>({parameter, n});
  STATIC_REQUIRE(
      std::same_as<decltype(reactive), math::Expr<math::Tensor<float, 2>>>);
  REQUIRE(reactive.evaluate()[1] == 3.f);
  parameter = 5;
  REQUIRE(reactive.evaluate()[0] == 5.f);
}

TEST_CASE(
    "Immutable tensor views find operators and named functions through ADL",
    "[math][tensor_ops][interop]") {
  auto values = math::tensor<float>({1, 2});
  auto view = values.view();
  auto sum = view + view;
  auto scaled = view * 2.f;
  auto divided = 4.f / view;
  auto difference = view - 1.f;
  auto negative = -view;
  auto sine = sin(view);
  auto magnitude = abs(view);
  auto squared = pow(view, 2.f);
  REQUIRE(sum[1] == 4.f);
  REQUIRE(scaled[1] == 4.f);
  REQUIRE(divided[1] == 2.f);
  REQUIRE(difference[1] == 1.f);
  REQUIRE(negative[1] == -2.f);
  REQUIRE(sine[1] == Catch::Approx(std::sin(2.f)));
  REQUIRE(magnitude[1] == 2.f);
  REQUIRE(squared[1] == 4.f);
  REQUIRE(matmul(view, view) == 5.f);
}

TEST_CASE(
    "Tensor expressions compose directly without views or using directives",
    "[math][tensor_ops][interop][expression]") {
  auto values = math::tensor<float>({0.5f, 1.f});
  auto eager = sin(values * values);
  STATIC_REQUIRE(std::same_as<decltype(eager), math::Tensor<float, 2>>);
  REQUIRE(eager[0] == Catch::Approx(std::sin(0.25f)));

  math::Param<decltype(values)> parameter{values};
  auto expression = sin(parameter * parameter);
  STATIC_REQUIRE(
      std::same_as<decltype(expression), math::Expr<math::Tensor<float, 2>>>);
  auto snapshot = expression.evaluate();
  REQUIRE(snapshot[1] == Catch::Approx(std::sin(1.f)));
  parameter = math::tensor<float>({1.f, 2.f});
  REQUIRE(expression.evaluate()[1] == Catch::Approx(std::sin(4.f)));
  REQUIRE(snapshot[1] == Catch::Approx(std::sin(1.f)));
}

TEST_CASE("Explicit element casts preserve logical shapes and compact types",
          "[math][tensor_ops][cast]") {
  auto input = math::tensor<double>({1.75, -2.5});
  auto repeated = math::broadcast_to<3, 2>(input).transpose();
  auto converted = math::astype<int>(repeated);
  STATIC_REQUIRE(std::same_as<decltype(converted), math::Tensor<int, 2, 3>>);
  REQUIRE(converted[0, 2] == 1);
  REQUIRE(converted[1, 1] == -2);
  REQUIRE(converted.size() == 6);
  REQUIRE(converted.storage_size() == 6);

  math::Vec<double, 2> vector{{1.75, -2.5}};
  auto compact = math::astype<float>(vector);
  STATIC_REQUIRE(std::same_as<decltype(compact), math::Vec<float, 2>>);
  REQUIRE(compact[1] == -2.5f);
  auto scalar = math::astype<int>(math::Tensor<double>{{2.75}});
  STATIC_REQUIRE(std::same_as<decltype(scalar), math::Tensor<int>>);
  REQUIRE(scalar[] == 2);

  double values[]{1.5, 2.5};
  std::mdspan<double, std::dextents<int, 1>> view{values, 2};
  auto dynamic = math::astype<float>(view);
  STATIC_REQUIRE(
      std::same_as<decltype(dynamic), math::Tensor<float, math::DynExtent>>);
  REQUIRE(dynamic.extent(0) == 2);
  REQUIRE(dynamic[1] == 2.5f);
}

TEST_CASE(
    "Tensor parameter updates require explicit conversion of promoted results",
    "[math][tensor_ops][cast][expression]") {
  using Value = math::Tensor<float, 2>;
  using ShortValue = math::Tensor<short, 2>;
  math::Param<Value> parameter{math::tensor<float>({2, 4})};
  const auto node = parameter.get_node();
  auto promoted = parameter * 0.5;
  STATIC_REQUIRE(
      std::same_as<decltype(promoted), math::Expr<math::Tensor<double, 2>>>);
  STATIC_REQUIRE(std::same_as<decltype(math::pow(parameter.get(), 2)),
                              math::Tensor<double, 2>>);
  auto converted = math::astype<float>(promoted);
  STATIC_REQUIRE(std::same_as<decltype(converted), math::Expr<Value>>);
  const auto snapshot = converted.evaluate();
  REQUIRE(snapshot[1] == 2.f);

  parameter = math::astype<float>(parameter.get() * 0.5);
  REQUIRE(parameter.get_node() == node);
  REQUIRE(parameter.get()[1] == 2.f);
  REQUIRE(converted.evaluate()[1] == 1.f);
  parameter.set(math::tensor<float>({6, 8}));
  REQUIRE(parameter.get_node() == node);
  REQUIRE(converted.evaluate()[1] == 4.f);
  REQUIRE(snapshot[1] == 2.f);
  parameter += math::tensor<float>({1, 2});
  REQUIRE(parameter.get_node() == node);
  REQUIRE(converted.evaluate()[1] == 5.f);

  STATIC_REQUIRE_FALSE(AddAssignable<math::Param<ShortValue>, ShortValue>);
  STATIC_REQUIRE(AddAssignable<math::Param<Value>, Value>);
  STATIC_REQUIRE_FALSE(
      std::is_assignable_v<math::Param<Value> &, math::Tensor<double, 2>>);
  math::Param<ShortValue> narrow{math::tensor<short>({1, 2})};
  narrow = math::astype<short>(narrow.get() + math::tensor<short>({3, 4}));
  REQUIRE(narrow.get()[1] == 6);
}

TEST_CASE("Compact multiplication is elementwise and matmul contracts",
          "[math][tensor_ops][interop]") {
  math::Matrix<float, 2, 2> matrix{{1, 2, 3, 4}};
  math::Vec<float, 2> vector{{5, 6}};
  auto scaled_columns = matrix * vector;
  auto squared = matrix * matrix;
  auto image = math::matmul(matrix, vector);
  auto composed = math::matmul(matrix, matrix);
  STATIC_REQUIRE(
      std::same_as<decltype(scaled_columns), math::Matrix<float, 2, 2>>);
  STATIC_REQUIRE(std::same_as<decltype(image), math::Vec<float, 2>>);
  REQUIRE(scaled_columns[1, 0] == 15.f);
  REQUIRE(scaled_columns[1, 1] == 24.f);
  REQUIRE(squared[1, 1] == 16.f);
  REQUIRE(image[1] == 39.f);
  REQUIRE(composed[1, 1] == 22.f);
  math::Param<decltype(matrix)> parameter{matrix};
  auto lazy_product = parameter * vector;
  REQUIRE(lazy_product.evaluate()[1, 1] == 24.f);
}
