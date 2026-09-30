#include <catch2/catch_test_macros.hpp>
#include <concepts>
#include <cstddef>
#include <mdspan>
#include <stdexcept>
#include <string>
#include <type_traits>

import math;

TEST_CASE("Matrix calls apply and compose linear maps",
          "[math][matmul][call]") {
  math::Matrix<int, 2, 3> a{{1, 2, 3, 4, 5, 6}};
  math::Matrix<double, 3, 2> b{{1, 2, 3, 4, 5, 6}};
  math::Vec<double, 2> x{{7, 8}};
  auto composed = a(b);
  STATIC_REQUIRE(std::same_as<decltype(composed), math::Matrix<double, 2, 2>>);
  REQUIRE(composed[0, 0] == 22);
  REQUIRE(composed[0, 1] == 28);
  REQUIRE(composed[1, 0] == 49);
  REQUIRE(composed[1, 1] == 64);

  auto nested = a(b(x));
  auto combined = composed(x);
  STATIC_REQUIRE(std::same_as<decltype(nested), math::Vec<double, 2>>);
  REQUIRE(nested[0] == 378);
  REQUIRE(nested[1] == 855);
  REQUIRE(combined[0] == nested[0]);
  REQUIRE(combined[1] == nested[1]);
}

TEST_CASE("Tensor calls accept readers and snapshot mutable operands",
          "[math][matmul][call]") {
  using Map = math::Tensor<float, math::DynExtent, 3>;
  auto a = math::tensor<float>(Map::Shape{2}, 1, 2, 3, 4, 5, 6);
  auto b = math::tensor<int>({{1, 2}, {3, 4}, {5, 6}});
  auto composed = a(b);
  STATIC_REQUIRE(std::same_as<decltype(composed),
                              math::Tensor<float, math::DynExtent, 2>>);
  float entries[]{7, 8};
  std::mdspan<float, std::dextents<int, 1>> x{entries, 2};
  REQUIRE(composed(x)[0] == 378.f);
  REQUIRE(a(b(x))[1] == 855.f);

  auto work = a.to_mutable();
  REQUIRE(work(b)[1, 1] == 64.f);
  math::Param<math::Vec<float, 2>> parameter{math::Vec<float, 2>{{7, 8}}};
  auto captured = work(b(parameter));
  work[0, 0] = 999.f;
  REQUIRE(captured.evaluate()[0] == 378.f);
  parameter = math::Vec<float, 2>{{1, 2}};
  REQUIRE(captured.evaluate()[0] == 78.f);
  REQUIRE(captured.evaluate()[1] == 177.f);

  math::Param<math::Tensor<float, math::DynExtent>> wrong_size{
      math::Tensor<float, math::DynExtent>(2)};
  auto tensor_capture = a(wrong_size);
  REQUIRE_THROWS_AS(tensor_capture.evaluate(), std::invalid_argument);
  REQUIRE_THROWS_AS(a(x), std::invalid_argument);
}

TEST_CASE("Matrix expression calls retain dependencies without evaluating them",
          "[math][matmul][call][expression]") {
  using Matrix = math::Matrix<float, 2, 2>;
  using Vector = math::Vec<float, 2>;
  math::Param<Matrix> parameter{Matrix{{1, 2, 0, 1}}};
  math::Param<Vector> x{Vector{{3, 4}}};
  int evaluations = 0;
  auto a = math::apply(
      [&](const Matrix &value) {
        ++evaluations;
        return value;
      },
      parameter);
  auto result = a(x);
  auto composed = a(parameter);
  auto eager_left = Matrix{{2, 0, 0, 3}}(x);
  auto eager_right = parameter(Vector{{3, 4}});
  STATIC_REQUIRE(std::same_as<decltype(result), math::Expr<Vector>>);
  STATIC_REQUIRE(std::same_as<decltype(composed), math::Expr<Matrix>>);
  REQUIRE(evaluations == 0);
  const auto snapshot = result.evaluate();
  REQUIRE(snapshot[0] == 11.f);
  REQUIRE(snapshot[1] == 4.f);
  REQUIRE(evaluations == 1);
  REQUIRE(composed.evaluate()[0, 1] == 4.f);
  REQUIRE(eager_left.evaluate()[1] == 12.f);
  REQUIRE(eager_right.evaluate()[0] == 11.f);

  x = Vector{{5, 6}};
  REQUIRE(result.evaluate()[0] == 17.f);
  REQUIRE(eager_left.evaluate()[1] == 18.f);
  parameter = Matrix{{2, 0, 0, 3}};
  REQUIRE(result.evaluate()[0] == 10.f);
  REQUIRE(result.evaluate()[1] == 18.f);
  REQUIRE(composed.evaluate()[1, 1] == 9.f);
  REQUIRE(eager_right.evaluate()[0] == 6.f);
  REQUIRE(snapshot[0] == 11.f);
  REQUIRE(evaluations == 2);
}

TEST_CASE("Tensor expression calls compose and snapshot borrowed readers",
          "[math][matmul][call][expression]") {
  math::Param<float> scale{2.f};
  auto a = math::tensor<float>({{scale, 0}, {0, 1}});
  auto b = math::tensor<float>({{1, 1}, {0, 1}});
  float values[]{3, 4};
  std::mdspan<float, std::extents<std::size_t, 2>> view{values};
  auto image = a(view);
  auto nested = a(b(view));
  auto composed = a(b)(view);
  auto reactive_right = b(a);
  auto both_reactive = a(a);
  STATIC_REQUIRE(
      std::same_as<decltype(image), math::Expr<math::Tensor<float, 2>>>);
  values[0] = 99.f;
  REQUIRE(image.evaluate()[0] == 6.f);
  REQUIRE(nested.evaluate()[0] == 14.f);
  REQUIRE(composed.evaluate()[0] == 14.f);
  REQUIRE(reactive_right.evaluate()[0, 1] == 1.f);
  REQUIRE(both_reactive.evaluate()[0, 0] == 4.f);
  scale = 3.f;
  REQUIRE(image.evaluate()[0] == 9.f);
  REQUIRE(nested.evaluate()[0] == 21.f);
  REQUIRE(composed.evaluate()[0] == 21.f);
  REQUIRE(both_reactive.evaluate()[0, 0] == 9.f);
}

TEST_CASE("Call syntax only accepts linear maps and vector or matrix arguments",
          "[math][matmul][call]") {
  using Vector = math::Vec<float, 2>;
  using Matrix = math::Matrix<float, 2, 2>;
  using Tensor = math::Tensor<float, 2, 2>;
  using Batch = math::Tensor<float, 1, 2, 2>;
  auto check_arguments = []<typename Map>() {
    STATIC_REQUIRE(std::invocable<const Map &, Vector>);
    STATIC_REQUIRE(std::invocable<const Map &, Matrix>);
    STATIC_REQUIRE(std::invocable<const Map &, math::Param<Vector>>);
    STATIC_REQUIRE(std::invocable<const Map &, math::Expr<Tensor>>);
    STATIC_REQUIRE_FALSE(std::invocable<const Map &, float>);
    STATIC_REQUIRE_FALSE(std::invocable<const Map &, std::string>);
    STATIC_REQUIRE_FALSE(std::invocable<const Map &, math::Tensor<float>>);
    STATIC_REQUIRE_FALSE(std::invocable<const Map &, math::Param<float>>);
    STATIC_REQUIRE_FALSE(std::invocable<const Map &, Batch>);
    STATIC_REQUIRE_FALSE(std::invocable<const Map &, math::Expr<Batch>>);
  };
  check_arguments.template operator()<Matrix>();
  check_arguments.template operator()<Tensor>();
  check_arguments.template operator()<math::MutableTensor<float, 2, 2>>();
  check_arguments.template operator()<math::Expr<Matrix>>();
  check_arguments.template operator()<math::Param<Tensor>>();
  STATIC_REQUIRE_FALSE(std::invocable<Vector, Vector>);
  STATIC_REQUIRE_FALSE(std::invocable<math::Tensor<float>, Vector>);
  STATIC_REQUIRE_FALSE(std::invocable<math::Tensor<float, 2>, Vector>);
  STATIC_REQUIRE_FALSE(std::invocable<math::MutableTensor<float, 2>, Vector>);
  STATIC_REQUIRE_FALSE(std::invocable<Batch, Vector>);
  STATIC_REQUIRE_FALSE(std::invocable<math::Expr<Batch>, Vector>);
  STATIC_REQUIRE_FALSE(std::invocable<math::Param<Vector>, Vector>);
  STATIC_REQUIRE_FALSE(std::invocable<math::Expr<float>, Vector>);
}
