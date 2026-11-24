module;

#include <concepts>
#include <memory>
#include <type_traits>
#include <utility>

export module smodel:transformable;
import :sobj;
import :spatial;
import math;

export namespace smodel {
// Default transform provider. An object can supply its own capability()
// instead.
class Transformable {
  math::Expr<Transform> local_transform_{Transform{}};

public:
  math::Expr<Transform> local_transform() const { return local_transform_; }

  // Existing descriptors keep the previous graph; rebuild them after authoring.
  template <typename Self>
  Self &set_transform(this Self &self, math::Expr<Transform> transform) {
    self.local_transform_ = std::move(transform);
    return self;
  }

  // Parenting keeps local coordinates. Rebuild descriptors after changing the
  // hierarchy; Params in the captured transform continue to update normally.
  template <typename Self>
  Self &set_parent(this Self &self, std::shared_ptr<const SObj> parent) {
    static_cast<SObj &>(self).set_parent_link(std::move(parent));
    return self;
  }

  template <typename Self>
  math::Expr<Transform> capability(this const Self &self,
                                   std::type_identity<Transform>) {
    if (const auto parent = self.parent())
      return *parent->template get_capability<Transform>() *
             self.local_transform_;
    return self.local_transform_;
  }

  // Translation uses parent axes; rotation and scaling use local axes.
  template <typename Self, detail::TransformScalar X, detail::TransformScalar Y,
            detail::TransformScalar Z>
  Self &translate(this Self &self, const X &x, const Y &y, const Z &z) {
    return self.set_transform(Transform::translation(x, y, z) *
                              self.local_transform_);
  }

  template <typename Self, typename V>
    requires std::same_as<math::expr_value_t<V>, math::Vec3>
  Self &translate(this Self &self, const V &offset) {
    return self.set_transform(Transform::translation(offset) *
                              self.local_transform_);
  }

  template <typename Self, detail::TransformScalar T>
  Self &rotate_x(this Self &self, const T &radians) {
    return self.set_transform(self.local_transform_ *
                              Transform::rotation_x(radians));
  }
  template <typename Self, detail::TransformScalar T>
  Self &rotate_y(this Self &self, const T &radians) {
    return self.set_transform(self.local_transform_ *
                              Transform::rotation_y(radians));
  }
  template <typename Self, detail::TransformScalar T>
  Self &rotate_z(this Self &self, const T &radians) {
    return self.set_transform(self.local_transform_ *
                              Transform::rotation_z(radians));
  }
  template <typename Self, detail::TransformScalar T>
  Self &scale(this Self &self, const T &factor) {
    return self.set_transform(self.local_transform_ *
                              Transform::uniform_scale(factor));
  }

  template <typename Self, typename Position>
    requires std::same_as<math::expr_value_t<Position>, LocalCoordinates>
  auto to_global(this const Self &self, const Position &position) {
    return smodel::to_global(*self.template get_capability<Transform>(),
                             position);
  }
  template <typename Self, typename Position>
    requires std::same_as<math::expr_value_t<Position>, GlobalCoordinates>
  auto to_local(this const Self &self, const Position &position) {
    return smodel::to_local(*self.template get_capability<Transform>(),
                            position);
  }
};
} // namespace smodel
