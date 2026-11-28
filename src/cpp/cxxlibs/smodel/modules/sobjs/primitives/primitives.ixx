module;
#include <type_traits>
#include <utility>
#include <vector>

export module smodel:sobj.primitives;

import math;
import :render_desc;
import :sobj;
import :spatial;
import :transformable;

export namespace smodel {
class Circle final : public CapSet<Circle, Transform, RenderDescription>,
                     public Transformable {
public:
  math::Expr<double> radius;
  Material material{Diffuse{}};

  explicit Circle(math::Expr<double> radius = 1.0)
      : radius(std::move(radius)) {}
  using Transformable::capability;
  RenderDescription capability(std::type_identity<RenderDescription>) const {
    return SurfaceDesc{DiskDesc{radius}, {material}};
  }
};

// An invisible parent: it renders nothing and only places its children.
class Group final : public CapSet<Group, Transform>, public Transformable {};

class Surface final : public CapSet<Surface, Transform, RenderDescription>,
                      public Transformable {
public:
  SurfaceDesc description;

  explicit Surface(SurfaceGeometry geometry,
                   std::vector<Material> materials = {Diffuse{}})
      : description{std::move(geometry), std::move(materials)} {}
  using Transformable::capability;
  RenderDescription capability(std::type_identity<RenderDescription>) const {
    return description;
  }
};

class PointLight final
    : public CapSet<PointLight, Transform, RenderDescription>,
      public Transformable {
public:
  PointLightDesc description;

  explicit PointLight(PointLightDesc light = {})
      : description(std::move(light)) {}
  using Transformable::capability;
  RenderDescription capability(std::type_identity<RenderDescription>) const {
    return description;
  }
};
}; // namespace smodel
