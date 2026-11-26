module;

#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <variant>

export module smodel:spatial;
import math;

export namespace smodel {
class Transform;

enum class CoordinateSpace { Local, Global };

// Positions, not directions. Local coordinates belong to the object used to
// convert them; the type does not identify a particular object.
template <CoordinateSpace Space> struct Coordinates {
  math::Vec3 value{};

  constexpr Coordinates() = default;
  constexpr Coordinates(double x, double y, double z) : value{{x, y, z}} {}
  constexpr explicit Coordinates(math::Vec3 value) : value(value) {}
  constexpr explicit operator math::Vec3() const { return value; }
  constexpr double &operator[](std::size_t axis) & { return value[axis]; }
  constexpr double operator[](std::size_t axis) const & { return value[axis]; }
};

using LocalCoordinates = Coordinates<CoordinateSpace::Local>;
using GlobalCoordinates = Coordinates<CoordinateSpace::Global>;
} // namespace smodel

// Declare these before Expr<Transform> instantiates graph nodes below.
export namespace math {
template <> TypeDesc type_descriptor<smodel::Transform>();
template <> ConstantView constant_view(const smodel::Transform &value);
template <> TypeDesc type_descriptor<smodel::LocalCoordinates>();
template <> TypeDesc type_descriptor<smodel::GlobalCoordinates>();
template <> ConstantView constant_view(const smodel::LocalCoordinates &value);
template <> ConstantView constant_view(const smodel::GlobalCoordinates &value);
} // namespace math

namespace smodel::detail {
template <typename T>
concept TransformScalar = std::convertible_to<math::expr_value_t<T>, double>;
} // namespace smodel::detail

namespace smodel::detail::homogeneous {
// clang-format off
inline constexpr math::Matrix4x4 identity{{
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1}};

// (x, y, z) -> (x, y, z, 0). Add w_axis to represent a position.
inline constexpr math::Matrix<double, 4, 3> append_zero_w{{
    1, 0, 0,
    0, 1, 0,
    0, 0, 1,
    0, 0, 0}};
// clang-format on

// (x, y, z, w) -> (x, y, z); division by w is a separate step.
inline constexpr auto select_xyz = append_zero_w.transpose();

// Dot with xyzw to select w; an outer product places a vector in column 3.
inline constexpr math::Vec<double, 4> w_axis{{0, 0, 0, 1}};
} // namespace smodel::detail::homogeneous

export namespace smodel {
struct Rect {
  math::Vec2 center{};
  math::Vec2 size{{2.0, 2.0}};
};

// Right-handed, column vectors: parent * local applies local first.
class Transform {
  math::Matrix4x4 values_ = detail::homogeneous::identity;

public:
  constexpr Transform() = default;
  constexpr explicit Transform(math::Matrix4x4 values) : values_(values) {}
  explicit Transform(const math::Tensor<double, 4, 4> &values) {
    for (std::size_t row = 0; row < 4; ++row)
      for (std::size_t column = 0; column < 4; ++column)
        values_[row, column] = values[row, column];
  }

  const math::Matrix4x4 &matrix() const & { return values_; }
  auto matrix() const && = delete;
  explicit operator math::Matrix4x4() const { return values_; }

  constexpr double &operator[](std::size_t row, std::size_t column) & {
    return values_[row, column];
  }
  constexpr double operator[](std::size_t row, std::size_t column) const & {
    return values_[row, column];
  }

  template <detail::TransformScalar X, detail::TransformScalar Y,
            detail::TransformScalar Z>
  static constexpr auto translation(const X &x, const Y &y, const Z &z) {
    if constexpr (math::IsExpr<X> || math::IsExpr<Y> || math::IsExpr<Z>) {
      const math::Expr<double> zero{0}, one{1};
      const math::Expr<double> entries[4][4]{
          {one, zero, zero, math::cast<double>(x)},
          {zero, one, zero, math::cast<double>(y)},
          {zero, zero, one, math::cast<double>(z)},
          {zero, zero, zero, one}};
      return from_entries(entries);
    } else {
      Transform transform;
      transform[0, 3] = x;
      transform[1, 3] = y;
      transform[2, 3] = z;
      return transform;
    }
  }

  static constexpr Transform translation(math::Vec3 offset) {
    return translation(offset[0], offset[1], offset[2]);
  }

  template <math::IsExpr V>
    requires std::same_as<math::expr_value_t<V>, math::Vec3>
  static auto translation(const V &offset);

  template <detail::TransformScalar X, detail::TransformScalar Y,
            detail::TransformScalar Z>
  static constexpr auto scale(const X &x, const Y &y, const Z &z) {
    using Scalar = std::conditional_t<math::IsExpr<X> || math::IsExpr<Y> ||
                                          math::IsExpr<Z>,
                                      math::Expr<double>, double>;
    const Scalar zero{0}, one{1};
    const Scalar entries[4][4]{{math::cast<double>(x), zero, zero, zero},
                               {zero, math::cast<double>(y), zero, zero},
                               {zero, zero, math::cast<double>(z), zero},
                               {zero, zero, zero, one}};
    return from_entries(entries);
  }

  template <detail::TransformScalar T>
  static constexpr auto uniform_scale(const T &factor) {
    const auto value = math::cast<double>(factor);
    return scale(value, value, value);
  }

  template <detail::TransformScalar T>
  static auto rotation_x(const T &radians) {
    return rotation(0, radians);
  }
  template <detail::TransformScalar T>
  static auto rotation_y(const T &radians) {
    return rotation(1, radians);
  }
  template <detail::TransformScalar T>
  static auto rotation_z(const T &radians) {
    return rotation(2, radians);
  }

  friend Transform operator*(const Transform &parent, const Transform &local) {
    return Transform{math::matmul(parent.values_, local.values_)};
  }

  // The affine matrix form maps every position to homogeneous w = 1.
  constexpr bool has_affine_form() const {
    return values_[3, 0] == 0 && values_[3, 1] == 0 && values_[3, 2] == 0 &&
           values_[3, 3] == 1;
  }

  // For affine transforms the upper 3×3 maps directions and the last column
  // places the local origin in the parent frame.
  constexpr math::Matrix<double, 3, 3> linear_part() const {
    math::Matrix<double, 3, 3> linear;
    for (std::size_t row = 0; row < 3; ++row)
      for (std::size_t column = 0; column < 3; ++column)
        linear[row, column] = values_[row, column];
    return linear;
  }
  constexpr math::Vec3 translation_part() const {
    return math::Vec3{{values_[0, 3], values_[1, 3], values_[2, 3]}};
  }

  Transform inverse() const {
    if (!has_affine_form())
      return Transform{math::inverse(values_)};

    // For an affine transform L*x + t, the inverse maps y to L^-1*(y - t).
    // Only the 3x3 linear part L needs a matrix solve.
    const auto translation = translation_part();
    for (std::size_t axis = 0; axis < 3; ++axis)
      if (!std::isfinite(translation[axis]))
        throw std::domain_error("Cannot invert a nonfinite transform");
    const auto inverse_linear = math::inverse(linear_part());
    Transform inverse;
    for (std::size_t row = 0; row < 3; ++row) {
      inverse[row, 3] =
          inverse_translation_component(inverse_linear, row, translation);
      for (std::size_t column = 0; column < 3; ++column)
        inverse[row, column] = inverse_linear[row, column];
    }
    return inverse;
  }

  // Keep w for clipping or points at infinity, before a perspective divide.
  math::Vec<double, 4> homogeneous(math::Vec<double, 4> value) const {
    return math::matmul(values_, value);
  }

  math::Vec3 point(math::Vec3 point) const {
    const auto projected =
        homogeneous(math::Vec<double, 4>{{point[0], point[1], point[2], 1}});
    return math::Vec3{{projected[0] / projected[3], projected[1] / projected[3],
                       projected[2] / projected[3]}};
  }

  // Transform a tangent at a point: projective scaling varies with position.
  // Differentiating xyz/w preserves the usual affine vector transform.
  math::Vec3 direction(math::Vec3 vector, math::Vec3 at_point = {}) const {
    const auto point = homogeneous(
        math::Vec<double, 4>{{at_point[0], at_point[1], at_point[2], 1}});
    const auto tangent =
        homogeneous(math::Vec<double, 4>{{vector[0], vector[1], vector[2], 0}});
    const auto w = point[3];
    return math::Vec3{{(tangent[0] - point[0] / w * tangent[3]) / w,
                       (tangent[1] - point[1] / w * tangent[3]) / w,
                       (tangent[2] - point[2] / w * tangent[3]) / w}};
  }

private:
  // Keep a small translation term when two much larger terms cancel in -L^-1*t.
  static double inverse_translation_component(
      const math::Matrix<double, 3, 3> &inverse_linear, std::size_t row,
      const math::Vec3 &translation) {
    long double sum = 0, correction = 0;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      const long double coefficient = -inverse_linear[row, axis];
      const long double offset = translation[axis];
      const long double term = coefficient * offset;
      const long double next = sum + term;
      // Neumaier summation also works on platforms where long double is double.
      correction += std::abs(sum) >= std::abs(term) ? (sum - next) + term
                                                    : (term - next) + sum;
      correction += std::fma(coefficient, offset, -term);
      sum = next;
    }
    const long double value = sum + correction;
    if (!std::isfinite(value) ||
        std::abs(value) > std::numeric_limits<double>::max())
      throw std::domain_error("Transform inverse is not finite");
    return static_cast<double>(value);
  }

  template <typename Scalar>
  static constexpr auto from_entries(const Scalar (&entries)[4][4]) {
    if constexpr (math::IsExpr<Scalar>) {
      // Fixed-size matrix construction keeps CPU evaluation in inline storage.
      auto matrix = [&]<std::size_t... I>(std::index_sequence<I...>) {
        using Constructor = math::Intrinsic<
            math::IntrinsicOpType::TensorConstruct,
            math::Matrix4x4(
                math::expr_value_t<decltype(entries[I / 4][I % 4])>...)>;
        return math::make_intrinsic(Constructor{math::Matrix4x4::Shape{}},
                                    entries[I / 4][I % 4]...);
      }(std::make_index_sequence<16>{});
      return math::make_intrinsic<math::IntrinsicOpType::Cast, Transform>(
          matrix);
    } else {
      math::Matrix4x4 matrix;
      for (std::size_t row = 0; row < 4; ++row)
        for (std::size_t column = 0; column < 4; ++column)
          matrix[row, column] = entries[row][column];
      return Transform{matrix};
    }
  }

  template <detail::TransformScalar T>
  static auto rotation(std::size_t axis, const T &radians) {
    using std::cos;
    using std::sin;
    const auto angle = math::cast<double>(radians);
    const auto first_axis = (axis + 1) % 3, second_axis = (axis + 2) % 3;
    const auto cosine = cos(angle), sine = sin(angle);
    using Scalar = std::remove_cvref_t<decltype(cosine)>;
    const Scalar zero{0}, one{1};
    Scalar entries[4][4]{{one, zero, zero, zero},
                         {zero, one, zero, zero},
                         {zero, zero, one, zero},
                         {zero, zero, zero, one}};
    entries[first_axis][first_axis] = entries[second_axis][second_axis] =
        cosine;
    entries[first_axis][second_axis] = -sine;
    entries[second_axis][first_axis] = sine;
    return from_entries(entries);
  }
};

template <math::IsExpr V>
  requires std::same_as<math::expr_value_t<V>, math::Vec3>
auto Transform::translation(const V &offset) {
  const auto offset_xyzw =
      math::matmul(detail::homogeneous::append_zero_w, offset);
  const auto translated_column =
      math::contract<std::index_sequence<>, std::index_sequence<>>(
          offset_xyzw, detail::homogeneous::w_axis);
  return math::make_intrinsic<math::IntrinsicOpType::Cast, Transform>(
      detail::homogeneous::identity + translated_column);
}

} // namespace smodel

namespace smodel::detail {
template <typename T> auto transform_matrix(const T &transform) {
  if constexpr (math::IsExpr<T>)
    return math::astype<math::Matrix4x4>(transform);
  else
    return static_cast<math::Matrix4x4>(transform);
}

template <typename Output, typename T, typename Position>
auto transform_position(const T &transform, const Position &position) {
  if constexpr (!math::IsExpr<T> && !math::IsExpr<Position>) {
    return Output{transform.point(position.value)};
  } else {
    const auto position_xyzw = math::matmul(homogeneous::append_zero_w,
                                            math::cast<math::Vec3>(position)) +
                               homogeneous::w_axis;
    const auto transformed_xyzw =
        math::matmul(transform_matrix(transform), position_xyzw);
    const auto xyz = math::matmul(homogeneous::select_xyz, transformed_xyzw);
    const auto w = math::matmul(homogeneous::w_axis, transformed_xyzw);
    return math::cast<Output>(xyz / w);
  }
}
} // namespace smodel::detail

export namespace smodel {

// Compose through MatMul so graph readers see a matrix product, not an opaque
// call.
template <typename A, typename B>
  requires((math::IsExpr<A> || math::IsExpr<B>) &&
           std::same_as<math::expr_value_t<A>, Transform> &&
           std::same_as<math::expr_value_t<B>, Transform>)
auto operator*(const A &parent, const B &local) {
  return math::make_intrinsic<math::IntrinsicOpType::Cast, Transform>(
      math::matmul(detail::transform_matrix(parent),
                   detail::transform_matrix(local)));
}

template <typename T, typename Position>
  requires(std::same_as<math::expr_value_t<T>, Transform> &&
           std::same_as<math::expr_value_t<Position>, LocalCoordinates>)
auto to_global(const T &local_to_global, const Position &position) {
  return detail::transform_position<GlobalCoordinates>(local_to_global,
                                                       position);
}

template <typename T, typename Position>
  requires(std::same_as<math::expr_value_t<T>, Transform> &&
           std::same_as<math::expr_value_t<Position>, GlobalCoordinates>)
auto to_local(const T &local_to_global, const Position &position) {
  if constexpr (math::IsExpr<T>) {
    // There is no inverse intrinsic yet; keep its inputs observable in a CPU
    // apply node. The point transform itself still uses numeric intrinsics.
    const auto inverse = math::apply(
        [](const Transform &transform) { return transform.inverse(); },
        local_to_global);
    return detail::transform_position<LocalCoordinates>(inverse, position);
  } else {
    return detail::transform_position<LocalCoordinates>(
        local_to_global.inverse(), position);
  }
}

// Retain these expressions in render/export descriptors. Reparenting requires
// querying the capability again; Param updates still reach the captured graph.
class TransformFrames {
  math::Expr<Transform> local_;
  math::Expr<Transform> parent_world_;
  math::Expr<Transform> world_;

public:
  // Without a parent, local and world share the same expression node.
  explicit TransformFrames(math::Expr<Transform> local)
      : local_(std::move(local)), parent_world_(Transform{}), world_(local_) {}

  TransformFrames(math::Expr<Transform> local,
                  math::Expr<Transform> parent_world)
      : local_(std::move(local)), parent_world_(std::move(parent_world)),
        world_(parent_world_ * local_) {}

  // Object-local -> parent, parent -> world, and object-local -> world.
  math::Expr<Transform> local_transform() const { return local_; }
  math::Expr<Transform> parent_world_transform() const { return parent_world_; }
  math::Expr<Transform> world_transform() const { return world_; }

  template <typename Position>
    requires std::same_as<math::expr_value_t<Position>, LocalCoordinates>
  auto to_global(const Position &position) const {
    return smodel::to_global(world_, position);
  }
  template <typename Position>
    requires std::same_as<math::expr_value_t<Position>, GlobalCoordinates>
  auto to_local(const Position &position) const {
    return smodel::to_local(world_, position);
  }
};

// Rect is in local XY coordinates; the transform places it in world space.
// A frame can also be a layout target. It does not imply clipping.
class Frame {
public:
  Rect rect;
  Transform transform;
};

// Front view of a Z-up world: local right/up/normal map to +X/+Z/-Y.
inline Frame front_frame(Rect rect = {}, math::Vec3 position = {}) {
  return {rect, Transform::translation(position) *
                    Transform::rotation_x(std::numbers::pi / 2.0)};
}

struct PerspectiveProjection {
  double vertical_fov = std::numbers::pi / 4.0; // Radians.
  double near_clip = 0.01;
  double far_clip = 1000.0;
};

struct OrthographicProjection {
  double near_clip = 0.01;
  double far_clip = 1000.0;
};

using Projection3D =
    std::variant<PerspectiveProjection, OrthographicProjection>;

class Camera2D {
public:
  // Camera-local axes, as in Blender: +X right, +Y up, looking down -Z.
  static constexpr math::Vec3 forward{{0.0, 0.0, -1.0}};
  Frame frame;
};

class Camera3D {
public:
  static constexpr math::Vec3 forward{{0.0, 0.0, -1.0}};
  Frame frame;
  Projection3D projection{PerspectiveProjection{}};
};
} // namespace smodel

export namespace math {
template <> inline TypeDesc type_descriptor<smodel::Transform>() {
  return {typeid(smodel::Transform),
          TensorType{ScalarKind::F64, {StaticDim{4}, StaticDim{4}}}};
}
template <> inline ConstantView constant_view(const smodel::Transform &value) {
  return constant_view(value.matrix());
}

template <> inline TypeDesc type_descriptor<smodel::LocalCoordinates>() {
  return {typeid(smodel::LocalCoordinates),
          TensorType{ScalarKind::F64, {StaticDim{3}}}};
}
template <> inline TypeDesc type_descriptor<smodel::GlobalCoordinates>() {
  return {typeid(smodel::GlobalCoordinates),
          TensorType{ScalarKind::F64, {StaticDim{3}}}};
}
template <>
inline ConstantView constant_view(const smodel::LocalCoordinates &value) {
  return constant_view(value.value);
}
template <>
inline ConstantView constant_view(const smodel::GlobalCoordinates &value) {
  return constant_view(value.value);
}
} // namespace math
