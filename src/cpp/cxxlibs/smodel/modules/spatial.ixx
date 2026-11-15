module;

#include <cmath>
#include <concepts>
#include <cstddef>
#include <numbers>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <variant>

export module smodel:spatial;
import math;

export namespace smodel {
class Transform;
}

// Declare these before Expr<Transform> instantiates graph nodes below.
export namespace math {
template <> TypeDesc type_descriptor<smodel::Transform>();
template <> ConstantView constant_view(const smodel::Transform &value);
} // namespace math

namespace smodel::detail {
template <typename T>
concept TransformScalar = std::convertible_to<math::expr_value_t<T>, double>;
} // namespace smodel::detail

export namespace smodel {
struct Rect {
  math::Vec2 center{};
  math::Vec2 size{{2.0, 2.0}};
};

// Right-handed, column vectors: parent * local applies local first.
class Transform {
  // clang-format off
  math::Matrix4x4 values_{{1.0, 0.0, 0.0, 0.0,
                          0.0, 1.0, 0.0, 0.0,
                          0.0, 0.0, 1.0, 0.0,
                          0.0, 0.0, 0.0, 1.0}};
  // clang-format on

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

  template <detail::TransformScalar T>
  static constexpr auto uniform_scale(const T &factor) {
    const auto scale = math::cast<double>(factor);
    using Scalar = std::remove_cvref_t<decltype(scale)>;
    const Scalar zero{0}, one{1};
    const Scalar entries[4][4]{{scale, zero, zero, zero},
                               {zero, scale, zero, zero},
                               {zero, zero, scale, zero},
                               {zero, zero, zero, one}};
    return from_entries(entries);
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
  // Embed XYZ in a homogeneous vector, then put it in the final matrix column.
  const math::Matrix<double, 4, 3> embed{{1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}};
  const math::Vec<double, 4> last_column{{0, 0, 0, 1}};
  const auto translated_column =
      math::contract<std::index_sequence<>, std::index_sequence<>>(
          math::matmul(embed, offset), last_column);
  const Transform identity;
  return math::make_intrinsic<math::IntrinsicOpType::Cast, Transform>(
      identity.matrix() + translated_column);
}

} // namespace smodel

namespace smodel::detail {
template <typename T> auto transform_matrix(const T &transform) {
  if constexpr (math::IsExpr<T>)
    return math::astype<math::Matrix4x4>(transform);
  else
    return static_cast<math::Matrix4x4>(transform);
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
} // namespace math
