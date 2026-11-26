module;
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <stdexcept>

module smodel;

namespace smodel {
void Animator::seek(double seconds) {
  if (!std::isfinite(seconds))
    throw std::invalid_argument("Animation time must be finite");
  clock_.set(seconds);
}

std::size_t Animator::for_each_frame(double fps,
                                     const std::function<void(std::size_t)> &draw) {
  const double first = start.count(), length = duration.count();
  if (!(std::isfinite(fps) && fps > 0 && std::isfinite(first) && length >= 0 &&
        std::isfinite(first + length)))
    throw std::invalid_argument("Invalid animation interval or frame rate");
  if (length * fps >=
      static_cast<double>(std::numeric_limits<std::size_t>::max()))
    throw std::length_error("Too many animation frames");
  if (length == 0)
    return 0;

  // A tracked Param still has a stored value that becomes visible on untrack().
  // Save both so rendering cannot change what the caller sees afterwards.
  const auto previous_source = clock_.tracked_expression();
  clock_.untrack();
  const double previous_time = clock_.get();
  const auto restore = [&] {
    clock_.set(previous_time);
    if (previous_source)
      clock_.track(*previous_source);
  };
  std::size_t index = 0;
  try {
    for (; static_cast<double>(index) / fps < length; ++index) {
      clock_.set(first + static_cast<double>(index) / fps);
      draw(index);
    }
  } catch (...) {
    restore();
    throw;
  }
  restore();
  return index;
}
} // namespace smodel
