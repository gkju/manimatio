module;
#include <bit>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

module render;
import math;

namespace render {
namespace {
// Base-2 radical-inverse order of 0..n-1, so neighbouring cells get offsets far apart.
std::vector<std::size_t> radical_inverse_order(std::size_t n) {
  std::vector<std::size_t> order{0};
  order.reserve(n);
  for (auto stride = std::bit_floor(n - 1); stride; stride /= 2) {
    const auto count = order.size();
    for (std::size_t i = 0; i < count; ++i)
      if (order[i] + stride < n)
        order.push_back(order[i] + stride);
  }
  return order;
}
} // namespace

PixelPattern stratified_pattern(std::size_t samples_per_axis) {
  const auto n = samples_per_axis;
  if (n == 0)
    throw std::invalid_argument("A pixel needs at least one sample per axis");
  const auto order = radical_inverse_order(n);
  // Stagger x by row and y by column so every sample has its own subpixel strip on both axes.
  const double cell_width = 1.0 / double(n);
  const double offset_spacing = 1.0 / (double(n) + 1.0);
  std::vector<math::Vec2> grid;
  grid.reserve(n * n);
  for (std::size_t row = 0; row < n; ++row) {
    const double x_in_cell = double(order[row] + 1) * offset_spacing;
    for (std::size_t col = 0; col < n; ++col) {
      const double y_in_cell = double(n - order[col]) * offset_spacing;
      grid.push_back(math::Vec2{{(double(col) + x_in_cell) * cell_width,
                                 (double(row) + y_in_cell) * cell_width}});
    }
  }
  // Mirroring every other pixel breaks up repeating diagonals without moving any strip.
  auto mirrored = grid;
  for (auto &offset : mirrored)
    offset[0] = 1.0 - offset[0];
  PixelPattern pattern{2, {}};
  pattern.cells = {grid, mirrored, mirrored, std::move(grid)};
  return pattern;
}
} // namespace render
