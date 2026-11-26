module;

#include <OpenColorIO/OpenColorIO.h>
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <stdexcept>

export module gfx:color;
import math;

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

// Shared by typed color conversions and display views used for output.
inline constexpr char ocio_config_name[] =
    "cg-config-v4.0.0_aces-v2.0_ocio-v2.5";

} // namespace gfx

namespace gfx::detail {

namespace OCIO = OCIO_NAMESPACE;

const OCIO::ConstConfigRcPtr &color_config() {
  // Keep space definitions independent of $OCIO and OCIO's default config.
  static const auto config =
      OCIO::Config::CreateFromBuiltinConfig(ocio_config_name);
  return config;
}

const char *linear_space_name(RgbSpace space) {
  switch (space) {
  case RgbSpace::AP1:
    return "ACEScg";
  case RgbSpace::Rec709:
    return "Linear Rec.709 (sRGB)";
  case RgbSpace::DisplayP3:
    return "Linear P3-D65";
  case RgbSpace::Rec2020:
    return "Linear Rec.2020";
  }
  throw std::invalid_argument("Unknown RGB space");
}

math::Vec3 apply_rgb(const OCIO::CPUProcessor &processor, math::Vec3 rgb) {
  // OCIO evaluates RGB in float32, including for Color<encoding, double>.
  math::Vec<float, 3> pixel{{float(rgb[0]), float(rgb[1]), float(rgb[2])}};
  processor.applyRGB(pixel.view().data_handle());
  return math::Vec3{{pixel[0], pixel[1], pixel[2]}};
}

// Forward decodes stored RGB to linear; inverse encodes it again.
OCIO::TransformRcPtr transfer_transform(TransferFunction transfer,
                                        OCIO::TransformDirection direction) {
  if (transfer == TransferFunction::SRGB) {
    auto curve = OCIO::ExponentWithLinearTransform::Create();
    curve->setGamma({2.4, 2.4, 2.4, 1.0});
    curve->setOffset({0.055, 0.055, 0.055, 0.0});
    curve->setNegativeStyle(OCIO::NEGATIVE_MIRROR);
    curve->setDirection(direction);
    return curve;
  }
  if (transfer == TransferFunction::PQ) {
    auto curve = OCIO::BuiltinTransform::Create();
    // OCIO's PQ curve produces nits/100; our linear absolute colors use nits.
    auto nits = OCIO::MatrixTransform::Create();
    const double scale[16]{100, 0, 0,   0, 0, 100, 0, 0,
                           0,   0, 100, 0, 0, 0,   0, 1};
    nits->setMatrix(scale);
    auto group = OCIO::GroupTransform::Create();
    if (direction == OCIO::TRANSFORM_DIR_FORWARD) {
      curve->setStyle("CURVE - ST-2084_to_LINEAR");
      group->appendTransform(curve);
      group->appendTransform(nits);
    } else {
      curve->setStyle("CURVE - LINEAR_to_ST-2084");
      nits->setDirection(OCIO::TRANSFORM_DIR_INVERSE);
      group->appendTransform(nits);
      group->appendTransform(curve);
    }
    return group;
  }
  throw std::invalid_argument("Expected an encoded transfer function");
}

template <TransferFunction Transfer, OCIO::TransformDirection Direction>
math::Vec3 apply_transfer(math::Vec3 rgb) {
  if constexpr (Transfer == TransferFunction::Linear) {
    return rgb;
  } else {
    static const auto processor =
        color_config()
            ->getProcessor(transfer_transform(Transfer, Direction))
            ->getOptimizedCPUProcessor(OCIO::OPTIMIZATION_LOSSLESS);
    return apply_rgb(*processor, rgb);
  }
}

template <RgbSpace From, RgbSpace To>
math::Vec3 convert_primaries(math::Vec3 rgb) {
  if constexpr (From == To) {
    return rgb;
  } else {
    static const auto processor =
        color_config()
            ->getProcessor(linear_space_name(From), linear_space_name(To))
            ->getOptimizedCPUProcessor(OCIO::OPTIMIZATION_LOSSLESS);
    return apply_rgb(*processor, rgb);
  }
}

// With a linear transfer curve, both premultiplied modes store the same values.
constexpr AlphaMode association(ColorEncoding encoding) {
  return encoding.transfer == TransferFunction::Linear &&
                 encoding.alpha == AlphaMode::PremultipliedEncoded
             ? AlphaMode::PremultipliedLinear
             : encoding.alpha;
}

template <ColorEncoding From, ColorEncoding To>
math::Vec3 convert_rgb(math::Vec3 rgb, double alpha) {
  constexpr auto from_alpha = association(From), to_alpha = association(To);
  if constexpr (From.space == To.space && From.transfer == To.transfer) {
    if constexpr (from_alpha == to_alpha)
      return rgb;
    // Encoded association is just multiplication; no transfer-curve round trip.
    if constexpr (From.transfer == TransferFunction::Linear ||
                  (from_alpha != AlphaMode::PremultipliedLinear &&
                   to_alpha != AlphaMode::PremultipliedLinear)) {
      if constexpr (from_alpha == AlphaMode::Straight)
        return rgb * alpha;
      else
        return alpha == 0 ? math::Vec3{} : rgb / alpha;
    }
  }

  constexpr bool keep_associated =
      from_alpha == AlphaMode::PremultipliedLinear &&
      to_alpha == AlphaMode::PremultipliedLinear;
  if constexpr (from_alpha == AlphaMode::PremultipliedEncoded)
    rgb = alpha == 0 ? math::Vec3{} : rgb / alpha;
  if constexpr (From.transfer == TransferFunction::PQ)
    for (std::size_t channel = 0; channel < rgb.size(); ++channel)
      if (!(rgb[channel] >= 0.0 && rgb[channel] <= 1.0))
        throw std::domain_error("PQ code values must be between 0 and 1");

  rgb = apply_transfer<From.transfer, OCIO::TRANSFORM_DIR_FORWARD>(rgb);
  if constexpr (from_alpha == AlphaMode::PremultipliedLinear &&
                !keep_associated)
    rgb = alpha == 0 ? math::Vec3{} : rgb / alpha;
  rgb = convert_primaries<From.space, To.space>(rgb);
  // Linear associated RGB can carry emission even when alpha is zero.
  if constexpr (to_alpha == AlphaMode::PremultipliedLinear && !keep_associated)
    rgb = rgb * alpha;

  if constexpr (To.transfer == TransferFunction::PQ) {
    // Absorb float32 conversion error at the endpoints, not gamut violations.
    const auto magnitude =
        std::max({std::abs(rgb[0]), std::abs(rgb[1]), std::abs(rgb[2])});
    const auto roundoff =
        64 * std::numeric_limits<float>::epsilon() * magnitude;
    for (std::size_t channel = 0; channel < rgb.size(); ++channel) {
      if (!std::isfinite(rgb[channel]) ||
          !(rgb[channel] >= -roundoff && rgb[channel] <= 10000.0 + roundoff))
        throw std::domain_error(
            "PQ requires luminance between 0 and 10000 nits");
      rgb[channel] = std::clamp(rgb[channel], 0.0, 10000.0);
    }
  }
  rgb = apply_transfer<To.transfer, OCIO::TRANSFORM_DIR_INVERSE>(rgb);
  if constexpr (to_alpha == AlphaMode::PremultipliedEncoded)
    rgb = rgb * alpha;
  return rgb;
}

} // namespace gfx::detail

export namespace gfx {

template <ColorEncoding Encoding, std::floating_point Channel = float>
struct Color {
  math::Vec<Channel, 4> rgba{{0, 0, 0, 1}};

  static constexpr ColorEncoding encoding = Encoding;
  using channel_type = Channel;

  static_assert(Encoding.transfer != TransferFunction::PQ ||
                    (Encoding.reference == ColorReference::Display &&
                     Encoding.luminance == LuminanceUnit::Nits),
                "PQ encodes absolute display luminance");

  constexpr Color() = default;
  // Components are already encoded. Alpha never passes through the RGB curve.
  constexpr Color(Channel red, Channel green, Channel blue, Channel alpha = 1)
      : rgba{{red, green, blue, alpha}} {}
  constexpr explicit Color(math::Vec<Channel, 4> rgba) : rgba(rgba) {}

  template <ColorEncoding From, std::floating_point OtherChannel>
    requires(From.reference == Encoding.reference &&
             From.luminance == Encoding.luminance)
  explicit Color(const Color<From, OtherChannel> &source) {
    if constexpr (From == Encoding) {
      for (std::size_t channel = 0; channel < 4; ++channel)
        rgba[channel] = static_cast<Channel>(source[channel]);
    } else {
      const auto rgb = detail::convert_rgb<From, Encoding>(
          math::Vec3{{double(source[0]), double(source[1]), double(source[2])}},
          source[3]);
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
