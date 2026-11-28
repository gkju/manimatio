module;

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <variant>

export module smodel:layout;
import math;
import :spatial;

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

// Negative extents would mirror the anchors.
void check_rect(const Rect &rect) {
  if (!is_finite(rect) || rect.size[0] < 0 || rect.size[1] < 0)
    throw std::invalid_argument("Layout bounds must be finite and nonnegative");
}

// The one scale invariant. Fitting a zero, infinite or NaN dimension gives a ratio
// that fails it, so the fits need no checks of their own.
double checked_scale(double factor) {
  if (!std::isfinite(factor) || factor <= 0)
    throw std::invalid_argument("Layout scale must be finite and positive");
  return factor;
}

double scale_to_width(const Rect &content, double width) {
  return checked_scale(width / content.size[0]);
}

double scale_to_height(const Rect &content, double height) {
  return checked_scale(height / content.size[1]);
}

double scale_to_fit(const Rect &content, const Rect &target) {
  return std::min(scale_to_width(content, target.size[0]),
                  scale_to_height(content, target.size[1]));
}

} // namespace smodel::detail

export namespace smodel {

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
          return detail::scale_to_width(content, sizing.width);
        else if constexpr (std::is_same_v<Sizing, FitHeight>)
          return detail::scale_to_height(content, sizing.height);
        else
          return detail::scale_to_fit(content, target.rect);
      },
      layout.sizing);
  const auto source_anchor = anchor_point(content, layout.source);
  const auto target_anchor = anchor_point(target.rect, layout.target);
  const math::Vec3 translation{
      {target_anchor[0] + layout.offset[0] - scale * source_anchor[0],
       target_anchor[1] + layout.offset[1] - scale * source_anchor[1], 0}};
  // Render checks only the authored placement of a drawing, so the layout's own
  // translation must be finite here.
  if (!std::isfinite(translation[0]) || !std::isfinite(translation[1]))
    throw std::invalid_argument("Layout anchors and offsets must be finite");
  return {content, target.transform * Transform::translation(translation) *
                       Transform::uniform_scale(scale)};
}

} // namespace smodel
