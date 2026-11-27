module;

#include <string>
#include <type_traits>
#include <utility>

export module smodel:sobj.typst;

import :sobj;
import :spatial;
import :transformable;
import :render_desc;
import :layout;
import gfx;
import math;

export namespace smodel {
class TypstObj final : public CapSet<TypstObj, Transform, RenderDescription>,
                       public Transformable {
public:
  math::Expr<gfx::TypstSource> source;
  Rect target_bounds;
  Layout layout;
  Material material{Emission{}};

  explicit TypstObj(math::Expr<gfx::TypstSource> source = gfx::TypstSource{})
      : source(std::move(source)) {}
  explicit TypstObj(std::string code) : TypstObj(gfx::typst(std::move(code))) {}
  explicit TypstObj(const math::Expr<std::string> &code)
      : TypstObj(gfx::typst(code)) {}

  using Transformable::capability;
  RenderDescription capability(std::type_identity<RenderDescription>) const {
    return SurfaceDesc{TypstDesc{source, target_bounds, layout}, {material}};
  }
};
} // namespace smodel
