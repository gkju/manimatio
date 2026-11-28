module;

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <format>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

export module gfx:typst_inputs;
import math;

export namespace gfx {
// A JSON value lets a binding pass arrays, dictionaries or null to Typst.
struct TypstJson {
  std::string json;
};
using TypstValue =
    std::variant<bool, std::int64_t, double, std::string, TypstJson>;

template <typename T> struct TypstBinding {
  std::string name;
  math::Expr<T> value;
};
} // namespace gfx

namespace gfx::detail {
constexpr std::string utf8_character(char32_t codepoint) {
  // Surrogates encode UTF-16 pairs; neither half alone is a character.
  if ((codepoint >= 0xd800 && codepoint <= 0xdfff) || codepoint > 0x10ffff)
    throw std::invalid_argument(
        std::format("Invalid Unicode scalar value U+{:04X}", static_cast<std::uint32_t>(codepoint)));
  const auto byte = [](char32_t bits) { return static_cast<char>(bits); };
  const auto continuation = [&](int shift) { return byte(0x80 | ((codepoint >> shift) & 0x3f)); };
  if (codepoint < 0x80)
    return {byte(codepoint)};
  if (codepoint < 0x800)
    return {byte(0xc0 | codepoint >> 6), continuation(0)};
  if (codepoint < 0x10000)
    return {byte(0xe0 | codepoint >> 12), continuation(6), continuation(0)};
  return {byte(0xf0 | codepoint >> 18), continuation(12), continuation(6), continuation(0)};
}

template <typename T>
inline constexpr bool copy_typst_range = std::is_array_v<T>;
template <typename T, std::size_t N>
inline constexpr bool copy_typst_range<std::span<T, N>> = true;
template <typename T>
inline constexpr bool copy_typst_range<std::initializer_list<T>> = true;

// Captions often outlive the buffers passed during scene authoring.
template <typename T> auto capture_typst_operand(const T &value) {
  if constexpr (math::IsExpr<T>)
    return math::Expr<math::expr_value_t<T>>{value.get_node()};
  else if constexpr (std::is_bounded_array_v<T> &&
                     std::same_as<std::remove_extent_t<T>, char>)
    return std::string(value,
                       std::find(std::begin(value), std::end(value), '\0'));
  else if constexpr (std::same_as<T, char *> || std::same_as<T, const char *>) {
    if (!value)
      throw std::invalid_argument("Null Typst string argument");
    return std::string(value);
  } else if constexpr (std::same_as<T, std::string_view>)
    return std::string(value);
  else if constexpr (copy_typst_range<T>) {
    std::vector<decltype(capture_typst_operand(*std::begin(value)))> elements;
    elements.reserve(std::size(value));
    for (const auto &element : value)
      elements.push_back(capture_typst_operand(element));
    return elements;
  } else
    return value;
}

} // namespace gfx::detail

export namespace gfx {
// Overload this alongside a user type to give it a native Typst representation.
template <typename T> TypstValue to_typst_value(const T &value) {
  if constexpr (std::same_as<T, bool> || std::same_as<T, std::string> ||
                std::same_as<T, TypstJson> || std::same_as<T, TypstValue>)
    return value;
  // String views and literals are text, not ranges of characters.
  else if constexpr (std::convertible_to<const T &, std::string_view>)
    return std::string(std::string_view(value));
  else if constexpr (std::same_as<T, char> || std::same_as<T, char8_t>)
    return std::string(1, static_cast<char>(value));
  // These satisfy std::integral too; this branch keeps U'Ω' from becoming 937.
  else if constexpr (std::same_as<T, wchar_t> || std::same_as<T, char16_t> ||
                     std::same_as<T, char32_t>)
    return detail::utf8_character(static_cast<char32_t>(value));
  else if constexpr (std::integral<T>) {
    if constexpr (std::numeric_limits<T>::digits >
                  std::numeric_limits<std::int64_t>::digits)
      if (!std::in_range<std::int64_t>(value))
        throw std::out_of_range("Typst integers are signed 64-bit values");
    return static_cast<std::int64_t>(value);
  } else if constexpr (std::floating_point<T>)
    return static_cast<double>(value);
  else {
    static_assert(!std::ranges::range<T>,
                  "Typst would receive this range as its formatted text; pass arrays as gfx::TypstJson");
    return std::format("{}", value);
  }
}

// Bind one graph input to the key that the document reads from sys.inputs.
template <typename T> auto typst_input(std::string name, const T &value) {
  auto argument = detail::capture_typst_operand(value);
  using Value = math::expr_value_t<decltype(argument)>;
  return TypstBinding<Value>{std::move(name), std::move(argument)};
}
} // namespace gfx
