module;

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <variant>

export module smodel:layout;
import math;
export import :spatial;

export namespace smodel {

// Fractions of local bounds: (0, 0) is bottom-left, (1, 1) is top-right.
using Anchor = math::Vec2;

namespace anchors {
inline constexpr Anchor BottomLeft{{0, 0}}, BottomCenter{{0.5, 0}},
    BottomRight{{1, 0}};
inline constexpr Anchor Left{{0, 0.5}}, Center{{0.5, 0.5}}, Right{{1, 0.5}};
inline constexpr Anchor TopLeft{{0, 1}}, TopCenter{{0.5, 1}}, TopRight{{1, 1}};
} // namespace anchors

constexpr math::Vec2 anchor_point(const Rect &rect, Anchor anchor) {
  return math::Vec2{{rect.center[0] + (anchor[0] - 0.5) * rect.size[0],
                     rect.center[1] + (anchor[1] - 0.5) * rect.size[1]}};
}

struct UniformScale {
  double factor = 1.0;
};
struct FitWidth {
  double width;
};
struct FitHeight {
  double height;
};
struct FitInside {};

struct Layout {
  std::variant<UniformScale, FitWidth, FitHeight, FitInside> sizing =
      UniformScale{};
  Anchor source = anchors::Center;
  Anchor target = anchors::Center;
  math::Vec2 offset{}; // In the target frame's local units.
};

} // namespace smodel

namespace smodel::detail {

void check_rect(const Rect &rect) {
  for (auto axis : {0, 1})
    if (!std::isfinite(rect.center[axis]) || !std::isfinite(rect.size[axis]) ||
        rect.size[axis] < 0)
      throw std::invalid_argument(
          "Layout bounds must be finite and nonnegative");
}

double checked_scale(double factor) {
  if (!std::isfinite(factor) || factor <= 0)
    throw std::invalid_argument("Layout scale must be finite and positive");
  return factor;
}

double fit_scale(double source, double target) {
  if (!(source > 0) || !std::isfinite(source))
    throw std::invalid_argument(
        "Cannot fit a zero or invalid content dimension");
  return checked_scale(target / source);
}

} // namespace smodel::detail

export namespace smodel {

inline double scale_to_width(const Rect &content, double width) {
  return detail::fit_scale(content.size[0], width);
}

inline double scale_to_height(const Rect &content, double height) {
  return detail::fit_scale(content.size[1], height);
}

inline double scale_to_fit(const Rect &content, const Rect &target) {
  detail::check_rect(content);
  detail::check_rect(target);
  // A line constrains scale only along its nonzero dimension.
  if (content.size[0] == 0)
    return scale_to_height(content, target.size[1]);
  if (content.size[1] == 0)
    return scale_to_width(content, target.size[0]);
  return std::min(scale_to_width(content, target.size[0]),
                  scale_to_height(content, target.size[1]));
}

// Preserve native content coordinates; fitting changes only its placement.
inline Frame place(const Rect &content, const Frame &target,
                   const Layout &layout = {}) {
  detail::check_rect(content);
  detail::check_rect(target.rect);
  const double scale = std::visit(
      [&](const auto &sizing) {
        using Sizing = std::remove_cvref_t<decltype(sizing)>;
        if constexpr (std::is_same_v<Sizing, UniformScale>)
          return detail::checked_scale(sizing.factor);
        else if constexpr (std::is_same_v<Sizing, FitWidth>)
          return scale_to_width(content, sizing.width);
        else if constexpr (std::is_same_v<Sizing, FitHeight>)
          return scale_to_height(content, sizing.height);
        else
          return scale_to_fit(content, target.rect);
      },
      layout.sizing);
  const auto source_anchor = anchor_point(content, layout.source);
  const auto target_anchor = anchor_point(target.rect, layout.target);
  const math::Vec3 translation{
      {target_anchor[0] + layout.offset[0] - scale * source_anchor[0],
       target_anchor[1] + layout.offset[1] - scale * source_anchor[1], 0}};
  if (!std::isfinite(translation[0]) || !std::isfinite(translation[1]))
    throw std::invalid_argument("Layout anchors and offsets must be finite");
  return {content, target.transform * Transform::translation(translation) *
                       Transform::uniform_scale(scale)};
}

} // namespace smodel
