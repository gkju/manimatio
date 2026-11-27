module;

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

module math;
import :linear_algebra;

namespace math::detail {
namespace {
template <typename T>
bool inverse_matches_identity(std::span<const T> matrix, std::span<const T> inverse, std::size_t size) {
  const auto tolerance = 8.L * size * std::numeric_limits<T>::epsilon();
  const auto check_identity = [&](auto left, auto right) {
    for (std::size_t row = 0; row < size; ++row) {
      for (std::size_t column = 0; column < size; ++column) {
        long double reference_sum = 0, sum_abs_products = 0;
        T matmul_sum = 0;
        for (std::size_t k = 0; k < size; ++k) {
          const T a = left[row * size + k], b = right[k * size + column];
          // Check each product in the type matmul uses. It can overflow even
          // when the final sum fits.
          const T product = a * b;
          if (!std::isfinite(product))
            throw std::domain_error("Matrix inverse product is not finite");
          matmul_sum += product;
          const long double reference_product = static_cast<long double>(a) * b;
          reference_sum += reference_product;
          sum_abs_products += std::abs(reference_product);
        }
        const auto expected = row == column ? 1.L : 0.L;
        const auto roundoff_bound = tolerance * sum_abs_products;
        const auto error = std::max(std::abs(reference_sum - expected),
                                    std::abs(matmul_sum - expected));
        // A diagonal error bound of 1 would accept 0 where the identity needs 1.
        if (!std::isfinite(matmul_sum) || !std::isfinite(reference_sum) ||
            !std::isfinite(roundoff_bound) || (row == column && roundoff_bound >= 1) ||
            error > std::max(tolerance, roundoff_bound))
          return false;
      }
    }
    return true;
  };
  // Rounding an inverse entry to zero can spoil only one multiplication order.
  return check_identity(matrix, inverse) && check_identity(inverse, matrix);
}

template <typename T>
void solve_identity(std::span<const T> matrix, std::span<T> inverse,
                    std::size_t size) {
  for (const auto value : matrix)
    if (!std::isfinite(value))
      throw std::domain_error("Cannot invert a nonfinite matrix");

  // Scaling each row to unit size can round a small entry to zero. Factor
  // the original entries in long double.
  std::vector<long double> factors(matrix.begin(), matrix.end());
  std::vector<std::size_t> row_order(size);
  std::iota(row_order.begin(), row_order.end(), std::size_t{});

  // Store L below the diagonal (its diagonal is one) and U on/above it.
  for (std::size_t column = 0; column < size; ++column) {
    auto pivot_row = column;
    for (std::size_t row = column + 1; row < size; ++row)
      if (std::abs(factors[row * size + column]) >
          std::abs(factors[pivot_row * size + column]))
        pivot_row = row;
    const auto pivot = factors[pivot_row * size + column];
    if (pivot == 0)
      throw std::domain_error("Cannot invert a singular matrix");
    if (!std::isfinite(pivot))
      throw std::domain_error("Matrix factorization is not finite");
    for (std::size_t entry = 0; entry < size; ++entry)
      std::swap(factors[column * size + entry],
                factors[pivot_row * size + entry]);
    std::swap(row_order[column], row_order[pivot_row]);
    for (std::size_t row = column + 1; row < size; ++row) {
      auto &lower = factors[row * size + column];
      const auto multiplier = lower / pivot;
      if (lower != 0 && multiplier == 0)
        throw std::domain_error("Matrix factorization underflowed");
      lower = multiplier;
      for (std::size_t entry = column + 1; entry < size; ++entry)
        factors[row * size + entry] =
            std::fma(-multiplier, factors[column * size + entry],
                     factors[row * size + entry]);
    }
  }

  // The right-hand side arrives in pivot order. Solve L and U in place.
  auto substitute = [&](std::span<long double> solution) {
    for (std::size_t row = 0; row < size; ++row) {
      for (std::size_t k = 0; k < row; ++k)
        solution[row] =
            std::fma(-factors[row * size + k], solution[k], solution[row]);
    }
    for (std::size_t row = size; row-- > 0;) {
      for (std::size_t k = row + 1; k < size; ++k)
        solution[row] =
            std::fma(-factors[row * size + k], solution[k], solution[row]);
      solution[row] /= factors[row * size + row];
    }
  };
  auto narrow = [](long double value) {
    if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<T>::max())
      throw std::domain_error("Matrix inverse is not finite");
    return static_cast<T>(value);
  };

  std::vector<long double> solution(size);
  for (std::size_t column = 0; column < size; ++column) {
    for (std::size_t row = 0; row < size; ++row)
      solution[row] = row_order[row] == column ? 1 : 0;
    substitute(solution);
    for (std::size_t row = 0; row < size; ++row)
      inverse[row * size + column] = narrow(solution[row]);
  }
  if (inverse_matches_identity<T>(matrix, inverse, size))
    return;

  // Refine each column x by solving A * correction = e_column - A * x.
  // Compensated products retain the residual even when long double is binary64.
  for (std::size_t column = 0; column < size; ++column) {
    for (std::size_t row = 0; row < size; ++row) {
      const auto original_row = row_order[row];
      CompensatedSum residual(original_row == column ? 1 : 0);
      for (std::size_t k = 0; k < size; ++k)
        residual.add_product(-matrix[original_row * size + k], inverse[k * size + column]);
      solution[row] = residual.value();
    }
    substitute(solution);
    for (std::size_t row = 0; row < size; ++row) {
      auto &entry = inverse[row * size + column];
      entry = narrow(entry + solution[row]);
    }
  }
  if (!inverse_matches_identity<T>(matrix, inverse, size))
    throw std::domain_error("Matrix inverse is numerically unreliable");
}
} // namespace

void inverse_lu(std::span<const float> matrix, std::span<float> inverse,
                std::size_t size) {
  solve_identity(matrix, inverse, size);
}
void inverse_lu(std::span<const double> matrix, std::span<double> inverse,
                std::size_t size) {
  solve_identity(matrix, inverse, size);
}
} // namespace math::detail
