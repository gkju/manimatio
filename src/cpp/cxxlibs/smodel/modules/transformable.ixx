module;

#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

export module smodel:transformable;
import :sobj;
import :spatial;
import math;

export namespace smodel {
template <> struct CapabilityTraits<Transform> {
  using value_type = TransformFrames;
  static constexpr std::string_view name = "smodel.transform";
  static constexpr auto core = CoreCapability::Transform;
};
} // namespace smodel

namespace smodel::detail {
template <typename T>
concept TransformOwner = std::derived_from<T, SObj> && requires {
  requires T::template provides_capability<Transform>;
};

// An SObj that inherits Transformable must list Transform in its CapSet.
// A standalone Transformable can also be edited as an object member.
template <typename T>
concept TransformAuthor = !std::derived_from<T, SObj> || TransformOwner<T>;
} // namespace smodel::detail

export namespace smodel {

// An object without a local frame shares its nearest ancestor's world frame.
inline std::optional<math::Expr<Transform>> nearest_world_transform(std::shared_ptr<const SObj> object) {
  for (; object; object = object->parent())
    if (auto frames = object->get_capability<Transform>())
      return frames->world_transform();
  return std::nullopt;
}

inline TransformFrames transform_frames(const SObj &owner,
                                        math::Expr<Transform> local) {
  if (auto parent_world = nearest_world_transform(owner.parent()))
    return {std::move(local), std::move(*parent_world)};
  return TransformFrames{std::move(local)};
}

// Owns the local expression and supplies the transform capability. Inherit this
// provider unchanged, or keep it as a member and forward frames(owner). Custom
// providers with different state should use CapSet without this mixin.
class Transformable {
public:
  // Each coordinate is an ordinary Expr handle in the object's parent frame.
  // Assigning one replaces just that coordinate's graph.
  class Position {
    friend class Transformable;
    std::array<math::Expr<double>, 3> axes_;
    explicit Position(const math::Expr<double> &zero)
        : axes_{zero, zero, zero} {}
    Position(math::Expr<double> x, math::Expr<double> y, math::Expr<double> z)
        : axes_{std::move(x), std::move(y), std::move(z)} {}
    bool same_inputs(const Position &other) const {
      return std::equal(axes_.begin(), axes_.end(), other.axes_.begin(),
                        [](const auto &a, const auto &b) {
                          return a.get_node() == b.get_node();
                        });
    }

  public:
    Position() : Position(math::Expr<double>{0.0}) {}
    math::Expr<double> &operator[](std::size_t axis) { return axes_.at(axis); }
    const math::Expr<double> &operator[](std::size_t axis) const {
      return axes_.at(axis);
    }

    Position &operator=(const math::Expr<math::Vec3> &xyz) {
      for (std::size_t axis = 0; axis < 3; ++axis)
        axes_[axis] = math::make_intrinsic<math::IntrinsicOpType::ElementAt>(xyz, axis);
      return *this;
    }
    operator math::Expr<math::Vec3>() const {
      using Construct = math::Intrinsic<math::IntrinsicOpType::TensorConstruct,
                                        math::Vec3(double, double, double)>;
      return math::make_intrinsic(Construct{math::Vec3::Shape{}}, axes_[0],
                                  axes_[1], axes_[2]);
    }
  };

  Position position;

private:
  using Matrix = math::Matrix4x4;
  using Op = math::IntrinsicOpType;

  struct Placement {
    math::Expr<Transform> transform;
    Position origin;
  };

  // Rotation and scale change the first three columns. Keeping them separate
  // lets an overwritten translation disappear from the expression graph.
  math::Expr<Matrix> basis_{detail::homogeneous::identity};
  // For a finite position, the last column stores (w*x, w*y, w*z, w).
  struct HomogeneousOrigin {
    math::Expr<double> w;
    Position numerator, cartesian;
  };
  std::optional<HomogeneousOrigin> homogeneous_origin_;
  // A caller can rebind position[axis] directly. Compare its nodes before reusing the matrix.
  mutable std::optional<Placement> cached_ = Placement{Transform{}, position};

  math::Expr<Transform> resolve_local() const {
    if (cached_ && position.same_inputs(cached_->origin))
      return cached_->transform;
    auto matrix = basis_;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      auto coordinate = position[axis];
      if (const auto &origin = homogeneous_origin_) {
        // Preserve the original homogeneous coordinate, including points at w = 0.
        coordinate = coordinate.get_node() == origin->cartesian[axis].get_node() ? origin->numerator[axis]
                                                                                 : coordinate * origin->w;
      }
      matrix = math::make_intrinsic<Op::WithElement>(matrix, coordinate, axis, 3uz);
    }
    if (homogeneous_origin_)
      matrix = math::make_intrinsic<Op::WithElement>(matrix, homogeneous_origin_->w, 3uz, 3uz);
    cached_ = Placement{math::cast<Transform>(matrix), position};
    return cached_->transform;
  }

  void translate_axes(const Position &offset) {
    auto &origin = homogeneous_origin_;
    if (origin) {
      // A parent-space translation also changes the basis if the bottom row has
      // a perspective term. An animated matrix can switch between both forms.
      auto bottom = [&](std::size_t col) { return math::make_intrinsic<Op::ElementAt>(basis_, 3uz, col); };
      const auto perspective = math::hypot(math::hypot(bottom(0), bottom(1)), bottom(2));
      const auto translation = Transform::translation(offset[0], offset[1], offset[2]);
      const auto translated = math::matmul(detail::transform_matrix(translation), basis_);
      basis_ = math::make_intrinsic<Op::Select>(math::cast<bool>(perspective), translated, basis_);
    }
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (origin && position[axis].get_node() == origin->cartesian[axis].get_node()) {
        origin->numerator[axis] = origin->numerator[axis] + offset[axis] * origin->w;
        origin->cartesian[axis] = origin->numerator[axis] / origin->w;
        position[axis] = origin->cartesian[axis];
      } else {
        position[axis] = position[axis] + offset[axis];
      }
    }
    cached_.reset();
  }

  void transform_basis(const auto &local) {
    basis_ = math::matmul(basis_, detail::transform_matrix(local));
    cached_.reset();
  }

public:
  // Pass the owning object when Transformable is one of its members.
  TransformFrames frames(const SObj &owner) const {
    return transform_frames(owner, resolve_local());
  }

  template <detail::TransformOwner Self>
  TransformFrames capability(this const Self &self,
                             std::type_identity<Transform>) {
    return self.frames(self);
  }

  template <detail::TransformAuthor Self>
  math::Expr<Transform> local_transform(this const Self &self) {
    return self.resolve_local();
  }
  template <detail::TransformOwner Self>
  math::Expr<Transform> parent_world_transform(this const Self &self) {
    return self.frames(self).parent_world_transform();
  }
  template <detail::TransformOwner Self>
  math::Expr<Transform> world_transform(this const Self &self) {
    return self.frames(self).world_transform();
  }

  template <detail::TransformAuthor Self> Self &set_transform(this Self &self, const Transform &transform) {
    if (!transform.has_affine_form())
      return self.set_transform(math::Expr<Transform>{transform});
    auto basis = transform.matrix();
    for (std::size_t axis = 0; axis < 3; ++axis) {
      self.position[axis] = basis[axis, 3];
      basis[axis, 3] = 0;
    }
    self.basis_ = basis;
    self.homogeneous_origin_.reset();
    self.cached_ = Placement{transform, self.position};
    return self;
  }

  template <detail::TransformAuthor Self>
  Self &set_transform(this Self &self, math::Expr<Transform> transform) {
    const auto matrix = detail::transform_matrix(transform);
    auto basis = matrix;
    HomogeneousOrigin origin{math::make_intrinsic<Op::ElementAt>(matrix, 3uz, 3uz), {}, {}};
    for (std::size_t axis = 0; axis < 3; ++axis) {
      origin.numerator[axis] = math::make_intrinsic<Op::ElementAt>(matrix, axis, 3uz);
      origin.cartesian[axis] = origin.numerator[axis] / origin.w;
    }
    for (std::size_t row = 0; row < 4; ++row)
      basis = math::make_intrinsic<Op::WithElement>(basis, 0., row, 3uz);
    self.basis_ = std::move(basis);
    self.position = origin.cartesian;
    self.homogeneous_origin_ = std::move(origin);
    self.cached_ = Placement{std::move(transform), self.position};
    return self;
  }

  // Translation uses parent axes. Rotation and scale use local axes.
  template <detail::TransformAuthor Self, detail::TransformScalar X,
            detail::TransformScalar Y, detail::TransformScalar Z>
  Self &translate(this Self &self, const X &x, const Y &y, const Z &z) {
    self.translate_axes(Position{math::cast<double>(x), math::cast<double>(y), math::cast<double>(z)});
    return self;
  }

  template <detail::TransformAuthor Self, typename V>
    requires std::same_as<math::expr_value_t<V>, math::Vec3>
  Self &translate(this Self &self, const V &offset) {
    Position components;
    components = math::cast<math::Vec3>(offset);
    self.translate_axes(components);
    return self;
  }

  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &rotate_x(this Self &self, const T &radians) {
    self.transform_basis(Transform::rotation_x(radians));
    return self;
  }
  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &rotate_y(this Self &self, const T &radians) {
    self.transform_basis(Transform::rotation_y(radians));
    return self;
  }
  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &rotate_z(this Self &self, const T &radians) {
    self.transform_basis(Transform::rotation_z(radians));
    return self;
  }
  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &scale(this Self &self, const T &factor) {
    self.transform_basis(Transform::uniform_scale(factor));
    return self;
  }
  template <detail::TransformAuthor Self, detail::TransformScalar X,
            detail::TransformScalar Y, detail::TransformScalar Z>
  Self &scale(this Self &self, const X &x, const Y &y, const Z &z) {
    self.transform_basis(Transform::scale(x, y, z));
    return self;
  }

  template <detail::TransformOwner Self, typename Point>
    requires std::same_as<math::expr_value_t<Point>, LocalCoordinates>
  auto to_global(this const Self &self, const Point &point) {
    return self.frames(self).to_global(point);
  }
  template <detail::TransformOwner Self, typename Point>
    requires std::same_as<math::expr_value_t<Point>, GlobalCoordinates>
  auto to_local(this const Self &self, const Point &point) {
    return self.frames(self).to_local(point);
  }
};
} // namespace smodel
