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

// A member provider can be authored on its own; an object must register it.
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
      for (std::size_t axis = 0; axis < 3; ++axis) {
        math::Vec3 direction;
        direction[axis] = 1;
        axes_[axis] = math::matmul(direction, xyz);
      }
      return *this;
    }
    operator math::Expr<math::Vec3>() const {
      using Construct = math::Intrinsic<math::IntrinsicOpType::TensorConstruct,
                                        math::Vec3(double, double, double)>;
      return math::make_intrinsic(Construct{math::Vec3::Shape{}}, axes_[0],
                                  axes_[1], axes_[2]);
    }
  };

private:
  struct Placement {
    math::Expr<Transform> transform{Transform{}};
    Position origin;
  };
  Placement authored_;
  mutable Placement resolved_ = authored_;

  math::Expr<Transform> resolve_local() const {
    if (position.same_inputs(resolved_.origin))
      return resolved_.transform;

    // Keep the original matrix entries for every axis the caller left alone.
    using namespace detail::homogeneous;
    math::Matrix4x4 keep_entries;
    std::fill_n(keep_entries.view().data_handle(), keep_entries.size(), 1.);
    Position replacement;
    for (std::size_t axis = 0; axis < 3; ++axis) {
      if (position[axis].get_node() != authored_.origin[axis].get_node()) {
        keep_entries[axis, 3] = 0;
        replacement[axis] = position[axis];
      }
    }
    const auto matrix = detail::transform_matrix(authored_.transform);
    // The last matrix column stores the origin as (w*x, w*y, w*z, w).
    const auto w = math::matmul(w_axis, math::matmul(matrix, w_axis));
    const auto xyz = static_cast<math::Expr<math::Vec3>>(replacement);
    const auto translation_column =
        math::contract<std::index_sequence<>, std::index_sequence<>>(
            math::matmul(append_zero_w, xyz) * w, w_axis);
    resolved_ = {math::cast<Transform>(matrix * keep_entries + translation_column), position};
    return resolved_.transform;
  }

public:
  Position position = authored_.origin;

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

  // Existing descriptors keep the previous graph; rebuild them after authoring.
  template <detail::TransformAuthor Self>
  Self &set_transform(this Self &self, math::Expr<Transform> transform) {
    using namespace detail::homogeneous;
    const auto origin =
        math::matmul(detail::transform_matrix(transform), w_axis);
    self.position =
        math::matmul(select_xyz, origin) / math::matmul(w_axis, origin);
    self.authored_ = {std::move(transform), self.position};
    self.resolved_ = self.authored_;
    return self;
  }

  // Translation uses parent axes; rotation and scaling use local axes.
  template <detail::TransformAuthor Self, detail::TransformScalar X,
            detail::TransformScalar Y, detail::TransformScalar Z>
  Self &translate(this Self &self, const X &x, const Y &y, const Z &z) {
    return self.set_transform(Transform::translation(x, y, z) *
                              self.resolve_local());
  }

  template <detail::TransformAuthor Self, typename V>
    requires std::same_as<math::expr_value_t<V>, math::Vec3>
  Self &translate(this Self &self, const V &offset) {
    return self.set_transform(Transform::translation(offset) *
                              self.resolve_local());
  }

  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &rotate_x(this Self &self, const T &radians) {
    return self.set_transform(self.resolve_local() *
                              Transform::rotation_x(radians));
  }
  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &rotate_y(this Self &self, const T &radians) {
    return self.set_transform(self.resolve_local() *
                              Transform::rotation_y(radians));
  }
  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &rotate_z(this Self &self, const T &radians) {
    return self.set_transform(self.resolve_local() *
                              Transform::rotation_z(radians));
  }
  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &scale(this Self &self, const T &factor) {
    return self.set_transform(self.resolve_local() *
                              Transform::uniform_scale(factor));
  }
  template <detail::TransformAuthor Self, detail::TransformScalar X,
            detail::TransformScalar Y, detail::TransformScalar Z>
  Self &scale(this Self &self, const X &x, const Y &y, const Z &z) {
    return self.set_transform(self.resolve_local() * Transform::scale(x, y, z));
  }

  template <detail::TransformOwner Self, typename Position>
    requires std::same_as<math::expr_value_t<Position>, LocalCoordinates>
  auto to_global(this const Self &self, const Position &position) {
    return self.frames(self).to_global(position);
  }
  template <detail::TransformOwner Self, typename Position>
    requires std::same_as<math::expr_value_t<Position>, GlobalCoordinates>
  auto to_local(this const Self &self, const Position &position) {
    return self.frames(self).to_local(position);
  }
};
} // namespace smodel
