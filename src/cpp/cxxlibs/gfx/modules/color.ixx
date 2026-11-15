module;

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <stdexcept>

export module gfx:color;

export namespace gfx {

// AP1 uses the ACES white point; the other spaces use D65.
enum class RgbSpace { AP1, Rec709, DisplayP3, Rec2020 };
enum class TransferFunction { Linear, SRGB, PQ };
enum class ColorReference { Scene, Display };
enum class LuminanceUnit { Relative, Nits };
enum class AlphaMode { Straight, PremultipliedLinear, PremultipliedEncoded };

struct ColorEncoding {
  RgbSpace space;
  TransferFunction transfer;
  ColorReference reference;
  LuminanceUnit luminance;
  AlphaMode alpha = AlphaMode::Straight;

  constexpr ColorEncoding with_alpha(AlphaMode mode) const {
    auto encoding = *this;
    encoding.alpha = mode;
    return encoding;
  }

  constexpr bool operator==(const ColorEncoding &) const = default;
};

namespace encodings {
inline constexpr ColorEncoding ACEScg{RgbSpace::AP1, TransferFunction::Linear,
                                      ColorReference::Scene,
                                      LuminanceUnit::Relative};
inline constexpr ColorEncoding SceneLinearRec709{
    RgbSpace::Rec709, TransferFunction::Linear, ColorReference::Scene,
    LuminanceUnit::Relative};
inline constexpr ColorEncoding LinearSRGB{
    RgbSpace::Rec709, TransferFunction::Linear, ColorReference::Display,
    LuminanceUnit::Relative};
inline constexpr ColorEncoding SRGB{RgbSpace::Rec709, TransferFunction::SRGB,
                                    ColorReference::Display,
                                    LuminanceUnit::Relative};
inline constexpr ColorEncoding DisplayP3{
    RgbSpace::DisplayP3, TransferFunction::SRGB, ColorReference::Display,
    LuminanceUnit::Relative};
inline constexpr ColorEncoding LinearRec2020Nits{
    RgbSpace::Rec2020, TransferFunction::Linear, ColorReference::Display,
    LuminanceUnit::Nits};
// These are PQ code values, not an ACES output transform.
inline constexpr ColorEncoding Rec2100PQ{
    RgbSpace::Rec2020, TransferFunction::PQ, ColorReference::Display,
    LuminanceUnit::Nits};
} // namespace encodings

} // namespace gfx

namespace gfx::detail {

using ColorVector = std::array<double, 3>;
using ColorMatrix = std::array<ColorVector, 3>;
using Chromaticity = std::array<double, 2>;

struct Chromaticities {
  std::array<Chromaticity, 3> primaries;
  Chromaticity white;
};

// CIE xy coordinates, from the ACEScg and CSS Color specifications.
constexpr Chromaticities chromaticities(RgbSpace space) {
  switch (space) {
  case RgbSpace::AP1:
    return {{{{0.713, 0.293}, {0.165, 0.830}, {0.128, 0.044}}},
            {0.32168, 0.33767}};
  case RgbSpace::Rec709:
    return {{{{0.640, 0.330}, {0.300, 0.600}, {0.150, 0.060}}},
            {0.3127, 0.3290}};
  case RgbSpace::DisplayP3:
    return {{{{0.680, 0.320}, {0.265, 0.690}, {0.150, 0.060}}},
            {0.3127, 0.3290}};
  case RgbSpace::Rec2020:
    return {{{{0.708, 0.292}, {0.170, 0.797}, {0.131, 0.046}}},
            {0.3127, 0.3290}};
  }
  throw std::invalid_argument("Unknown RGB space");
}

constexpr ColorVector xyz(Chromaticity xy) {
  return {xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]};
}

constexpr ColorVector multiply(ColorMatrix matrix, ColorVector vector) {
  ColorVector product{};
  for (std::size_t row = 0; row < 3; ++row)
    for (std::size_t column = 0; column < 3; ++column)
      product[row] += matrix[row][column] * vector[column];
  return product;
}

constexpr ColorMatrix multiply(ColorMatrix left, ColorMatrix right) {
  ColorMatrix product{};
  for (std::size_t row = 0; row < 3; ++row)
    for (std::size_t column = 0; column < 3; ++column)
      for (std::size_t inner = 0; inner < 3; ++inner)
        product[row][column] += left[row][inner] * right[inner][column];
  return product;
}

// Only used with the nonsingular, constant color matrices below.
constexpr ColorMatrix inverse(ColorMatrix matrix) {
  ColorMatrix adjugate{};
  // In 3x3, cyclic row/column order supplies the cofactor signs.
  for (std::size_t row = 0; row < 3; ++row) {
    for (std::size_t column = 0; column < 3; ++column) {
      auto next_row = (row + 1) % 3, last_row = (row + 2) % 3;
      auto next_column = (column + 1) % 3, last_column = (column + 2) % 3;
      adjugate[column][row] =
          matrix[next_row][next_column] * matrix[last_row][last_column] -
          matrix[next_row][last_column] * matrix[last_row][next_column];
    }
  }
  const double determinant = matrix[0][0] * adjugate[0][0] +
                             matrix[0][1] * adjugate[1][0] +
                             matrix[0][2] * adjugate[2][0];
  for (auto &row : adjugate)
    for (auto &entry : row)
      entry /= determinant;
  return adjugate;
}

constexpr ColorMatrix rgb_to_xyz(Chromaticities space) {
  ColorMatrix basis{};
  for (std::size_t column = 0; column < 3; ++column) {
    const auto primary = xyz(space.primaries[column]);
    for (std::size_t row = 0; row < 3; ++row)
      basis[row][column] = primary[row];
  }
  // Scale each primary so RGB (1, 1, 1) maps to the space's white.
  const auto scale = multiply(inverse(basis), xyz(space.white));
  for (auto &row : basis)
    for (std::size_t column = 0; column < 3; ++column)
      row[column] *= scale[column];
  return basis;
}

constexpr ColorMatrix conversion_matrix(RgbSpace from, RgbSpace to) {
  const auto source = chromaticities(from), target = chromaticities(to);
  auto to_xyz = rgb_to_xyz(source);
  if (source.white != target.white) {
    // Bradford adaptation preserves neutrals across ACES white and D65.
    constexpr ColorMatrix bradford{{{0.8951, 0.2664, -0.1614},
                                    {-0.7502, 1.7135, 0.0367},
                                    {0.0389, -0.0685, 1.0296}}};
    const auto source_white = multiply(bradford, xyz(source.white));
    const auto target_white = multiply(bradford, xyz(target.white));
    auto adapted = bradford;
    for (std::size_t row = 0; row < 3; ++row)
      for (auto &entry : adapted[row])
        entry *= target_white[row] / source_white[row];
    to_xyz = multiply(multiply(inverse(bradford), adapted), to_xyz);
  }
  return multiply(inverse(rgb_to_xyz(target)), to_xyz);
}

inline constexpr double pq_m1 = 2610.0 / 16384.0;
inline constexpr double pq_m2 = 2523.0 / 32.0;
inline constexpr double pq_c1 = 3424.0 / 4096.0;
inline constexpr double pq_c2 = 2413.0 / 128.0;
inline constexpr double pq_c3 = 2392.0 / 128.0;

double decode_channel(double encoded, TransferFunction transfer) {
  switch (transfer) {
  case TransferFunction::Linear:
    return encoded;
  case TransferFunction::SRGB: {
    const auto magnitude = std::abs(encoded);
    return magnitude <= 0.04045
               ? encoded / 12.92
               : std::copysign(std::pow((magnitude + 0.055) / 1.055, 2.4),
                               encoded);
  }
  case TransferFunction::PQ: {
    if (!(encoded >= 0.0 && encoded <= 1.0))
      throw std::domain_error("PQ code values must be between 0 and 1");
    const auto power = std::pow(encoded, 1.0 / pq_m2);
    return 10000.0 *
           std::pow(std::max(power - pq_c1, 0.0) / (pq_c2 - pq_c3 * power),
                    1.0 / pq_m1);
  }
  }
  throw std::invalid_argument("Unknown transfer function");
}

double encode_channel(double linear, TransferFunction transfer,
                      double roundoff = 0) {
  switch (transfer) {
  case TransferFunction::Linear:
    return linear;
  case TransferFunction::SRGB: {
    const auto magnitude = std::abs(linear);
    return magnitude <= 0.0031308
               ? linear * 12.92
               : std::copysign(1.055 * std::pow(magnitude, 1.0 / 2.4) - 0.055,
                               linear);
  }
  case TransferFunction::PQ: {
    // Only absorb arithmetic error; gamut mapping belongs to the view
    // transform.
    if (!std::isfinite(linear) ||
        !(linear >= -roundoff && linear <= 10000.0 + roundoff))
      throw std::domain_error("PQ requires luminance between 0 and 10000 nits");
    const auto power =
        std::pow(std::clamp(linear, 0.0, 10000.0) / 10000.0, pq_m1);
    return std::pow((pq_c1 + pq_c2 * power) / (1.0 + pq_c3 * power), pq_m2);
  }
  }
  throw std::invalid_argument("Unknown transfer function");
}

// With a linear transfer curve, both premultiplied modes store the same values.
constexpr AlphaMode association(ColorEncoding encoding) {
  return encoding.transfer == TransferFunction::Linear &&
                 encoding.alpha == AlphaMode::PremultipliedEncoded
             ? AlphaMode::PremultipliedLinear
             : encoding.alpha;
}

template <ColorEncoding From, ColorEncoding To>
ColorVector convert_rgb(ColorVector rgb, double alpha,
                        double source_precision) {
  constexpr auto from_alpha = association(From), to_alpha = association(To);
  if constexpr (From.space == To.space && From.transfer == To.transfer) {
    if constexpr (from_alpha == to_alpha)
      return rgb;
    // Encoded association is just multiplication; no transfer-curve round trip.
    if constexpr (From.transfer == TransferFunction::Linear ||
                  (from_alpha != AlphaMode::PremultipliedLinear &&
                   to_alpha != AlphaMode::PremultipliedLinear)) {
      for (auto &channel : rgb) {
        if constexpr (from_alpha == AlphaMode::Straight)
          channel *= alpha;
        else
          channel = alpha == 0 ? 0 : channel / alpha;
      }
      return rgb;
    }
  }

  constexpr bool keep_associated =
      from_alpha == AlphaMode::PremultipliedLinear &&
      to_alpha == AlphaMode::PremultipliedLinear;
  for (auto &channel : rgb) {
    if constexpr (from_alpha == AlphaMode::PremultipliedEncoded)
      channel = alpha == 0 ? 0 : channel / alpha;
    channel = decode_channel(channel, From.transfer);
    if constexpr (from_alpha == AlphaMode::PremultipliedLinear &&
                  !keep_associated)
      channel = alpha == 0 ? 0 : channel / alpha;
  }
  if constexpr (From.space != To.space) {
    constexpr auto matrix = conversion_matrix(From.space, To.space);
    rgb = multiply(matrix, rgb);
  }
  // Linear associated RGB can carry emission even when alpha is zero.
  if constexpr (to_alpha == AlphaMode::PremultipliedLinear && !keep_associated)
    for (auto &channel : rgb)
      channel *= alpha;

  double roundoff = 0;
  if constexpr (To.transfer == TransferFunction::PQ) {
    // PQ's inverse subtracts nearly equal terms, magnifying double roundoff.
    auto precision = 1024 * std::numeric_limits<double>::epsilon();
    // Decoding stored PQ magnifies quantization error, especially near peak
    // white.
    if constexpr (From.transfer == TransferFunction::PQ)
      precision = std::max(precision, 64 * source_precision);
    const auto magnitude =
        std::max({std::abs(rgb[0]), std::abs(rgb[1]), std::abs(rgb[2])});
    roundoff = precision * magnitude;
  }
  for (auto &channel : rgb) {
    channel = encode_channel(channel, To.transfer, roundoff);
    if constexpr (to_alpha == AlphaMode::PremultipliedEncoded)
      channel *= alpha;
  }
  return rgb;
}

} // namespace gfx::detail

export namespace gfx {

template <ColorEncoding Encoding, std::floating_point Channel = float>
struct Color {
  std::array<Channel, 4> rgba{0, 0, 0, 1};

  static constexpr ColorEncoding encoding = Encoding;
  using channel_type = Channel;

  static_assert(Encoding.transfer != TransferFunction::PQ ||
                    (Encoding.reference == ColorReference::Display &&
                     Encoding.luminance == LuminanceUnit::Nits),
                "PQ encodes absolute display luminance");

  constexpr Color() = default;
  // Components are already encoded. Alpha never passes through the RGB curve.
  constexpr Color(Channel red, Channel green, Channel blue, Channel alpha = 1)
      : rgba{red, green, blue, alpha} {}
  constexpr explicit Color(std::array<Channel, 4> rgba) : rgba(rgba) {}

  template <ColorEncoding From, std::floating_point OtherChannel>
    requires(From.reference == Encoding.reference &&
             From.luminance == Encoding.luminance)
  explicit Color(const Color<From, OtherChannel> &source) {
    if constexpr (From == Encoding) {
      for (std::size_t channel = 0; channel < 4; ++channel)
        rgba[channel] = static_cast<Channel>(source[channel]);
    } else {
      const auto rgb = detail::convert_rgb<From, Encoding>(
          {double(source[0]), double(source[1]), double(source[2])}, source[3],
          std::numeric_limits<OtherChannel>::epsilon());
      for (std::size_t channel = 0; channel < 3; ++channel)
        rgba[channel] = static_cast<Channel>(rgb[channel]);
      rgba[3] = static_cast<Channel>(source[3]);
    }
  }

  constexpr Channel &operator[](std::size_t channel) { return rgba[channel]; }
  constexpr const Channel &operator[](std::size_t channel) const {
    return rgba[channel];
  }
};

} // namespace gfx
