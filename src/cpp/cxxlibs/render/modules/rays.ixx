export module render:rays;
export import math;

export namespace render {

struct Ray {
  math::Vec3 origin{};
  math::Vec3 direction{{0, 0, -1}};

  // Parameter t is a distance only when direction has unit length.
  constexpr math::Vec3 at(double t) const {
    return math::Vec3{{origin[0] + t * direction[0],
                       origin[1] + t * direction[1],
                       origin[2] + t * direction[2]}};
  }
};

} // namespace render
