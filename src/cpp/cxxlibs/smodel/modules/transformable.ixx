module;

#include <concepts>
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

// Parents without a transform contribute no spatial mapping. The nearest
// transform provider's world expression already includes its own ancestors.
inline TransformFrames transform_frames(const SObj &owner,
                                        math::Expr<Transform> local) {
  for (auto ancestor = owner.parent(); ancestor;
       ancestor = ancestor->parent()) {
    if (auto frames = ancestor->get_capability<Transform>())
      return {std::move(local), frames->world_transform()};
  }
  return TransformFrames{std::move(local)};
}

// Owns the local expression and supplies the transform capability. Inherit this
// provider unchanged, or keep it as a member and forward frames(owner). Custom
// providers with different state should use CapSet without this mixin.
class Transformable {
  math::Expr<Transform> local_transform_{Transform{}};

public:
  // An explicit owner also lets this provider live in an object's member.
  TransformFrames frames(const SObj &owner) const {
    return transform_frames(owner, local_transform_);
  }

  template <detail::TransformOwner Self>
  TransformFrames capability(this const Self &self,
                             std::type_identity<Transform>) {
    return self.frames(self);
  }

  template <detail::TransformAuthor Self>
  math::Expr<Transform> local_transform(this const Self &self) {
    return self.local_transform_;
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
    self.local_transform_ = std::move(transform);
    return self;
  }

  // Translation uses parent axes; rotation and scaling use local axes.
  template <detail::TransformAuthor Self, detail::TransformScalar X,
            detail::TransformScalar Y, detail::TransformScalar Z>
  Self &translate(this Self &self, const X &x, const Y &y, const Z &z) {
    return self.set_transform(Transform::translation(x, y, z) *
                              self.local_transform_);
  }

  template <detail::TransformAuthor Self, typename V>
    requires std::same_as<math::expr_value_t<V>, math::Vec3>
  Self &translate(this Self &self, const V &offset) {
    return self.set_transform(Transform::translation(offset) *
                              self.local_transform_);
  }

  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &rotate_x(this Self &self, const T &radians) {
    return self.set_transform(self.local_transform_ *
                              Transform::rotation_x(radians));
  }
  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &rotate_y(this Self &self, const T &radians) {
    return self.set_transform(self.local_transform_ *
                              Transform::rotation_y(radians));
  }
  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &rotate_z(this Self &self, const T &radians) {
    return self.set_transform(self.local_transform_ *
                              Transform::rotation_z(radians));
  }
  template <detail::TransformAuthor Self, detail::TransformScalar T>
  Self &scale(this Self &self, const T &factor) {
    return self.set_transform(self.local_transform_ *
                              Transform::uniform_scale(factor));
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
