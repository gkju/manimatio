module;

#include "rust/cxx.h"
#include "rust_bridge/lib.h"
#include <cstddef>
#include <span>
#include <utility>

module gfx;
import math;

namespace gfx::detail {
esdt::DistanceTransform transform_coverage(std::span<const float> coverage, std::size_t width,
                                           std::size_t height) {
  math::MutableTensor<float, math::DynExtent, math::DynExtent> distances(height, width);
  math::MutableTensor<std::size_t, math::DynExtent, math::DynExtent> sources(height, width);
  manimatio::rust::compute_esdt(width, height, {coverage.data(), coverage.size()},
                                {distances.view().data_handle(), coverage.size()},
                                {sources.view().data_handle(), coverage.size()});
  return {std::move(distances).freeze(), std::move(sources).freeze()};
}
} // namespace gfx::detail
