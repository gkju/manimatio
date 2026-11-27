module;

#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

export module math:linear_algebra;
import :tensor_traits;
import :tensor_ops;

namespace math::detail {
// The solver takes contiguous rows. inverse() packs strided input before calling it.
void inverse_lu(std::span<const float> matrix, std::span<float> inverse,
                std::size_t size);
void inverse_lu(std::span<const double> matrix, std::span<double> inverse,
                std::size_t size);
} // namespace math::detail

export namespace math {
// Accumulate a dot product while retaining small terms lost to cancellation.
class CompensatedSum {
  long double sum_, correction_ = 0;

public:
  explicit CompensatedSum(long double initial = 0) : sum_(initial) {}

  void add_product(long double a, long double b) {
    const long double term = a * b;
    const long double next = sum_ + term;
    correction_ += std::abs(sum_) >= std::abs(term) ? (sum_ - next) + term : (term - next) + sum_;
    correction_ += std::fma(a, b, -term);
    sum_ = next;
  }
  long double value() const { return sum_ + correction_; }
};

// Invert a square float or double matrix. A Matrix returns a Matrix.
// Other tensor-like inputs return a Tensor with the same static extents.
template <TensorLike A>
  requires(std::remove_cvref_t<A>::rank() == 2 &&
           detail::static_extents_agree(detail::shape_t<A>::static_extent(0),
                                        detail::shape_t<A>::static_extent(1)) &&
           (std::same_as<detail::element_t<A>, float> ||
            std::same_as<detail::element_t<A>, double>))
auto inverse(const A &matrix) {
  using T = detail::element_t<A>;
  const auto shape = detail::read_shape(matrix);
  const auto size = shape.extent(0);
  if (size != shape.extent(1))
    throw std::invalid_argument("Matrix inverse requires a square shape");
  std::vector<T> row_major(size * size), inverted(size * size);
  for (std::size_t row = 0; row < size; ++row)
    for (std::size_t column = 0; column < size; ++column)
      row_major[row * size + column] = static_cast<T>(matrix[row, column]);
  if (size != 0)
    detail::inverse_lu(row_major, inverted, size);

  return detail::generate_tensor_result<
      T, detail::elementwise_result_kind<decltype(shape), A>>(
      shape,
      [&](const auto &index) { return inverted[index[0] * size + index[1]]; });
}
} // namespace math
