#include <catch2/catch_test_macros.hpp>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

import math;

namespace {
template <typename T>
concept WritableElement = requires(T &value) { value[0] = 1; };
template <typename T>
concept TemporaryView = requires(T &&value) { std::move(value).view(); };
template <typename T>
concept LvalueFreeze = requires(T &value) { value.freeze(); };
template <typename T>
concept Transposable = requires(T &value) { value.transpose(); };
template <typename T, std::size_t... Axes>
concept Permutable = requires(T &value) { value.template permute<Axes...>(); };

struct Tracked {
  inline static int copies = 0;
  inline static int moves = 0;
  int value = 0;

  Tracked() = default;
  Tracked(const Tracked &other) : value(other.value) { ++copies; }
  Tracked(Tracked &&other) noexcept : value(other.value) { ++moves; }
  Tracked &operator=(const Tracked &other) {
    value = other.value;
    ++copies;
    return *this;
  }
  Tracked &operator=(Tracked &&other) noexcept {
    value = other.value;
    ++moves;
    return *this;
  }
};
} // namespace

TEST_CASE("Tensor shapes support static dynamic and scalar extents",
          "[math][tensor]") {
  using Mixed =
      math::MutableTensor<double, math::DynExtent, 3, math::DynExtent>;
  STATIC_REQUIRE(std::is_constructible_v<Mixed, int, unsigned>);
  STATIC_REQUIRE_FALSE(std::is_constructible_v<Mixed, int>);
  STATIC_REQUIRE_FALSE(std::is_constructible_v<Mixed, int, int, int>);

  Mixed values(2, 4u);
  REQUIRE(values.rank() == 3);
  REQUIRE(values.extent(0) == 2);
  REQUIRE(values.extent(1) == 3);
  REQUIRE(values.extent(2) == 4);
  REQUIRE(values.size() == 24);
  values[1, 2, 3] = 9;
  REQUIRE(values.view().data_handle()[23] == 9);

  Mixed empty;
  REQUIRE(empty.size() == 0);
  REQUIRE(empty.extent(1) == 3);
  auto transposed_empty = std::move(empty).freeze().transpose();
  REQUIRE(transposed_empty.size() == 0);
  REQUIRE(transposed_empty.extent(2) == 3);

  math::MutableTensor<int> scalar;
  REQUIRE(scalar.rank() == 0);
  REQUIRE(scalar.size() == 1);
  scalar[] = 4;
  auto frozen_scalar = std::move(scalar).freeze().permute<>();
  REQUIRE(frozen_scalar[] == 4);

  math::Tensor<int, 2, 3> fixed{{1, 2, 3, 4, 5, 6}};
  REQUIRE(fixed[1, 2] == 6);
  math::Tensor<int, math::DynExtent, 3> from_shape(math::Tensor<int, math::DynExtent, 3>::Shape{2, 3});
  REQUIRE(from_shape.size() == 6);
}

TEST_CASE("Tensor API enforces snapshot constness and borrowed lifetimes",
          "[math][tensor]") {
  using Frozen = math::Tensor<int, 3>;
  using Mutable = math::MutableTensor<int, 3>;
  STATIC_REQUIRE_FALSE(WritableElement<Frozen>);
  STATIC_REQUIRE(WritableElement<Mutable>);
  STATIC_REQUIRE(std::is_same_v<decltype(std::declval<Frozen &>().view()[0]),
                                const int &>);
  STATIC_REQUIRE(
      std::is_same_v<decltype(std::declval<const Mutable &>().view()[0]),
                     const int &>);
  STATIC_REQUIRE(
      std::is_same_v<decltype(std::declval<Mutable &>().view()[0]), int &>);
  STATIC_REQUIRE_FALSE(TemporaryView<Frozen>);
  STATIC_REQUIRE_FALSE(TemporaryView<const Frozen>);
  STATIC_REQUIRE_FALSE(TemporaryView<Mutable>);
  STATIC_REQUIRE_FALSE(TemporaryView<const Mutable>);
  STATIC_REQUIRE_FALSE(LvalueFreeze<Mutable>);
  STATIC_REQUIRE_FALSE(Transposable<Frozen>);
  STATIC_REQUIRE_FALSE(Transposable<Mutable>);

  using Matrix = math::Tensor<int, 2, 3>;
  STATIC_REQUIRE(Permutable<Matrix, 1, 0>);
  STATIC_REQUIRE_FALSE(Permutable<Matrix, 0, 0>);
  STATIC_REQUIRE_FALSE(Permutable<Matrix, 0>);
  STATIC_REQUIRE_FALSE(Permutable<Matrix, 0, 2>);
}

TEST_CASE("Small tensor copies and permutations share immutable storage",
          "[math][tensor]") {
  math::Tensor<int, 2, 3> original{{1, 2, 3, 4, 5, 6}};
  auto copy = original;
  REQUIRE(copy.view().data_handle() == original.view().data_handle());
  auto moved = std::move(copy);
  REQUIRE(moved.view().data_handle() == original.view().data_handle());
  REQUIRE(moved[1, 2] == 6);

  auto borrowed = original.view();
  auto transposed = original.transpose();
  STATIC_REQUIRE(std::is_same_v<decltype(transposed), math::Tensor<int, 3, 2>>);
  REQUIRE(transposed.view().data_handle() == borrowed.data_handle());
  REQUIRE(transposed.view().stride(0) == 1);
  REQUIRE(transposed.view().stride(1) == 3);
  REQUIRE(transposed[2, 1] == 6);
  REQUIRE(transposed[1, 0] == 2);
  auto rvalue_transposed = std::move(original).transpose();
  REQUIRE(rvalue_transposed.view().data_handle() == borrowed.data_handle());
  REQUIRE(original.view().data_handle() == borrowed.data_handle());
  REQUIRE(borrowed[1, 2] == 6);
  auto changed =
      transposed.updated([](auto &out) { out[1, 0] = out[2, 1] + 10; });
  REQUIRE(changed[1, 0] == 16);
  REQUIRE(transposed[1, 0] == 2);
  REQUIRE(original[0, 1] == 2);

  auto surviving = [] {
    math::Tensor<int, 2, 3> local{{1, 2, 3, 4, 5, 6}};
    return local.transpose();
  }();
  REQUIRE(surviving[2, 1] == 6);
}

TEST_CASE("Tensor permutations never copy or move elements at any size",
          "[math][tensor]") {
  auto check = []<std::size_t N>() {
    math::MutableTensor<Tracked, N, N> work;
    work[0, 1].value = 7;
    auto *allocation = work.view().data_handle();
    Tracked::copies = 0;
    Tracked::moves = 0;

    auto tensor = std::move(work).freeze();
    auto copy = tensor;
    auto transposed = tensor.transpose();
    auto permuted = std::move(tensor).template permute<1, 0>();
    REQUIRE(tensor.view().data_handle() == allocation);
    REQUIRE(copy.view().data_handle() == allocation);
    REQUIRE(transposed.view().data_handle() == allocation);
    REQUIRE(permuted.view().data_handle() == allocation);
    REQUIRE(tensor[0, 1].value == 7);
    REQUIRE(transposed[1, 0].value == 7);
    REQUIRE(permuted[1, 0].value == 7);
    REQUIRE(Tracked::copies == 0);
    REQUIRE(Tracked::moves == 0);
  };
  check.template operator()<2>();
  check.template operator()<8>();
}

TEST_CASE("Batched tensor transposes and permutations retain shared storage",
          "[math][tensor]") {
  math::MutableTensor<int, math::DynExtent, 3, 4> work(2);
  for (std::size_t b = 0; b < 2; ++b)
    for (std::size_t m = 0; m < 3; ++m)
      for (std::size_t n = 0; n < 4; ++n)
        work[b, m, n] = static_cast<int>(100 * b + 10 * m + n);

  auto *allocation = work.view().data_handle();
  auto tensor = std::move(work).freeze();
  REQUIRE(tensor.view().data_handle() == allocation);
  auto transposed = tensor.transpose();
  STATIC_REQUIRE(std::is_same_v<decltype(transposed),
                                math::Tensor<int, math::DynExtent, 4, 3>>);
  REQUIRE(transposed.view().data_handle() == allocation);
  REQUIRE(transposed.view().stride(0) == 12);
  REQUIRE(transposed.view().stride(1) == 1);
  REQUIRE(transposed.view().stride(2) == 4);

  auto permuted = tensor.permute<2, 0, 1>();
  STATIC_REQUIRE(std::is_same_v<decltype(permuted),
                                math::Tensor<int, 4, math::DynExtent, 3>>);
  REQUIRE(permuted.view().data_handle() == allocation);
  auto restored = permuted.permute<1, 2, 0>();
  for (std::size_t b = 0; b < 2; ++b)
    for (std::size_t m = 0; m < 3; ++m)
      for (std::size_t n = 0; n < 4; ++n) {
        REQUIRE(transposed[b, n, m] == tensor[b, m, n]);
        REQUIRE(permuted[n, b, m] == tensor[b, m, n]);
        REQUIRE(restored[b, m, n] == tensor[b, m, n]);
      }

  // The surviving permutation retains its allocation, not the original object.
  tensor = decltype(tensor){};
  REQUIRE(permuted[3, 1, 2] == 123);
}

TEST_CASE("Mutable tensor copies and lvalue permutations never alias writes",
          "[math][tensor]") {
  math::MutableTensor<int, 4, 8> original;
  original[1, 2] = 7;
  auto copy = original;
  REQUIRE(copy.view().data_handle() != original.view().data_handle());
  copy[1, 2] = 9;
  REQUIRE(original[1, 2] == 7);

  auto transposed = original.transpose();
  REQUIRE(transposed.view().data_handle() != original.view().data_handle());
  transposed[2, 1] = 11;
  REQUIRE(original[1, 2] == 7);

  auto *allocation = copy.view().data_handle();
  auto reordered = std::move(copy).transpose();
  REQUIRE(reordered.view().data_handle() == allocation);
  REQUIRE(reordered[2, 1] == 9);
  auto frozen = std::move(reordered).freeze();
  REQUIRE(frozen.view().data_handle() == allocation);

  math::MutableTensor<int, 4, 8> assigned;
  assigned = original;
  assigned[1, 2] = 20;
  REQUIRE(original[1, 2] == 7);
}

TEST_CASE("Mutable tensor workspaces always preserve the immutable input",
          "[math][tensor]") {
  using Tensor = math::Tensor<int, math::DynExtent>;
  Tensor source(32);
  auto *allocation = source.view().data_handle();
  auto work = std::move(source).to_mutable();
  REQUIRE(work.view().data_handle() != allocation);
  REQUIRE(source.view().data_handle() == allocation);
  auto *working_allocation = work.view().data_handle();
  work[7] = 12;
  REQUIRE(source[7] == 0);
  auto frozen = std::move(work).freeze();
  REQUIRE(frozen.view().data_handle() == working_allocation);

  auto alias = frozen;
  auto detached = std::move(frozen).to_mutable();
  REQUIRE(detached.view().data_handle() != working_allocation);
  detached[7] = 20;
  REQUIRE(alias[7] == 12);
  REQUIRE(frozen[7] == 12);

  auto preserve = alias.to_mutable();
  preserve[7] = 30;
  REQUIRE(alias[7] == 12);
}

TEST_CASE("Updated callbacks can read write and preserve snapshots",
          "[math][tensor]") {
  using Tensor = math::Tensor<int, math::DynExtent>;
  Tensor input(32);
  const int *working_allocation = nullptr;
  auto result = input.updated([&](auto &out) {
    STATIC_REQUIRE(std::is_same_v<std::remove_cvref_t<decltype(out)>,
                                  math::MutableTensor<int, math::DynExtent>>);
    working_allocation = out.view().data_handle();
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = i == 0 ? 1 : out[i - 1] + 1;
  });
  REQUIRE(result[31] == 32);
  REQUIRE(input[31] == 0);
  REQUIRE(result.view().data_handle() == working_allocation);
  REQUIRE(result.view().data_handle() != input.view().data_handle());

  auto *allocation = result.view().data_handle();
  auto changed = std::move(result).updated([](auto &out) { out[0] = out[31]; });
  REQUIRE(changed.view().data_handle() != allocation);
  REQUIRE(changed[0] == 32);
  REQUIRE(result.view().data_handle() == allocation);
  REQUIRE(result[0] == 1);

  REQUIRE_THROWS_AS(input.updated([](auto &out) {
    out[0] = 99;
    throw std::runtime_error("cancel update");
  }),
                    std::runtime_error);
  REQUIRE(input[0] == 0);
}

TEST_CASE("Tensor shapes reject invalid sizes without allocating",
          "[math][tensor]") {
  using Tensor = math::Tensor<double, math::DynExtent, math::DynExtent>;
  REQUIRE_THROWS_AS(Tensor(-1, 3), std::invalid_argument);
  REQUIRE_THROWS_AS(Tensor(std::numeric_limits<std::size_t>::max(), 2),
                    std::length_error);
  // The element count fits, but its byte count does not.
  REQUIRE_THROWS_AS((math::MutableTensor<double, math::DynExtent>(
                        std::numeric_limits<std::size_t>::max())),
                    std::length_error);
  using Empty = math::Tensor<int, math::DynExtent, 0, 3>;
  Empty empty(4);
  auto transposed = empty.transpose();
  REQUIRE(transposed.size() == 0);
  REQUIRE(transposed.view().stride(0) > 0);
  REQUIRE(transposed.view().stride(1) > 0);
  REQUIRE(transposed.view().stride(2) > 0);

  math::MutableTensor<bool, math::DynExtent> flags(32);
  flags[31] = true;
  REQUIRE(std::move(flags).freeze()[31]);
}

TEST_CASE(
    "Tensor graph evaluation agrees with eager updates and keeps snapshots",
    "[math][tensor][expr]") {
  using Tensor = math::Tensor<int, math::DynExtent, 3, 4>;
  math::Param<Tensor> input{Tensor(2)};
  auto operation = [](const Tensor &value) {
    return value.transpose().updated(
        [](auto &out) { out[1, 2, 1] = out[1, 2, 1] + 7; });
  };

  auto graph = math::apply(operation, input);
  auto first = graph.evaluate();
  auto eager = operation(input.evaluate());
  REQUIRE(first[1, 2, 1] == eager[1, 2, 1]);
  REQUIRE(first[1, 2, 1] == 7);
  REQUIRE(input.evaluate()[1, 1, 2] == 0);

  auto cached = graph.evaluate();
  REQUIRE(cached.view().data_handle() == first.view().data_handle());
  auto changed_local = std::move(cached).to_mutable();
  changed_local[1, 2, 1] = 99;
  REQUIRE(graph.evaluate()[1, 2, 1] == 7);

  input = input.evaluate().updated([](auto &out) { out[1, 1, 2] = 10; });
  auto next = graph.evaluate();
  REQUIRE(next[1, 2, 1] == operation(input.evaluate())[1, 2, 1]);
  REQUIRE(next[1, 2, 1] == 17);
  REQUIRE(first[1, 2, 1] == 7);
}

TEST_CASE("Renderer math types have compact value storage", "[math][small]") {
  STATIC_REQUIRE(sizeof(math::Vec2) == 2 * sizeof(double));
  STATIC_REQUIRE(sizeof(math::Vec3) == 3 * sizeof(double));
  STATIC_REQUIRE(sizeof(math::Matrix4x4) == 16 * sizeof(double));
  STATIC_REQUIRE(std::is_trivially_copyable_v<math::Vec3>);
  STATIC_REQUIRE(std::is_trivially_copyable_v<math::Matrix4x4>);
  constexpr math::Vec2 point{{2.0, 3.0}};
  STATIC_REQUIRE(point[0] == 2.0);
  STATIC_REQUIRE(point[1] == 3.0);
  STATIC_REQUIRE(point.x() == 2.0);
  STATIC_REQUIRE(point.y() == 3.0);
  STATIC_REQUIRE(point.size() == 2);

  math::Matrix4x4 matrix;
  REQUIRE(matrix.rank() == 2);
  REQUIRE(matrix.size() == 16);
  REQUIRE(matrix[1, 2] == 0.0);
  matrix[1, 2] = 7.0;
  REQUIRE(matrix.view().data_handle()[6] == 7.0);

  constexpr math::Matrix<int, 2, 3> rectangular{{1, 2, 3, 4, 5, 6}};
  constexpr auto transposed = rectangular.transpose();
  STATIC_REQUIRE(transposed.extent(0) == 3);
  STATIC_REQUIRE(transposed.extent(1) == 2);
  STATIC_REQUIRE(transposed[2, 1] == 6);
}

TEST_CASE("Inline vector views preserve ownership and constness",
          "[math][small]") {
  math::Vec3 original{{1.0, 2.0, 3.0}};
  auto copy = original;
  copy.view()[0] = 10.0;
  REQUIRE(original[0] == 1.0);
  REQUIRE(copy[0] == 10.0);

  auto moved = std::move(copy);
  moved.view()[1] = 20.0;
  REQUIRE(moved[1] == 20.0);
  REQUIRE(original[1] == 2.0);

  const auto &read_only = original;
  STATIC_REQUIRE(std::is_same_v<decltype(read_only.view()[0]), const double &>);
  STATIC_REQUIRE_FALSE(TemporaryView<math::Vec3>);
  STATIC_REQUIRE_FALSE(TemporaryView<const math::Vec3>);
}

TEST_CASE("Renderer vectors work as expression values", "[math][small][expr]") {
  math::Param<math::Vec3> position{math::Vec3{{1.0, 2.0, 3.0}}};
  auto x = math::apply([](math::Vec3 p) { return p[0]; }, position);
  REQUIRE(x.evaluate() == 1.0);

  position = math::Vec3{{4.0, 5.0, 6.0}};
  REQUIRE(x.evaluate() == 4.0);
}
