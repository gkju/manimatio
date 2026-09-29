module;

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

export module math:array;

export namespace math {

// A flat, exclusively owned allocation. Copies are deep; no shape or layout.
template <typename T> class Array {
  std::unique_ptr<T[]> buffer;
  std::size_t count = 0;

public:
  using value_type = T;

  Array() = default;

  explicit Array(std::size_t count) : count(count) {
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
      throw std::length_error("Array allocation is too large");
    if (count != 0)
      buffer = std::make_unique<T[]>(count);
  }

  explicit Array(std::span<const T> values) : Array(values.size()) {
    std::copy(values.begin(), values.end(), buffer.get());
  }

  Array(const Array &other) : Array(other.view()) {}
  Array(Array &&other) noexcept
      : buffer(std::move(other.buffer)), count(std::exchange(other.count, 0)) {}

  Array &operator=(Array other) noexcept {
    buffer.swap(other.buffer);
    std::swap(count, other.count);
    return *this;
  }

  std::size_t size() const noexcept { return count; }
  T *data() noexcept { return buffer.get(); }
  const T *data() const noexcept { return buffer.get(); }

  T &operator[](std::size_t index) { return buffer[index]; }
  const T &operator[](std::size_t index) const { return buffer[index]; }

  std::span<T> view() & { return {data(), count}; }
  std::span<const T> view() const & { return {data(), count}; }
  auto view() && = delete;
  auto view() const && = delete;
};
} // namespace math
