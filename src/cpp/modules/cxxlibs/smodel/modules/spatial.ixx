module;

#include <cstddef>
#include <numbers>
#include <variant>

export module smodel:spatial;
import math;

export namespace smodel {
struct Rect {
  math::Vec2 center{};
  math::Vec2 size{{2.0, 2.0}};
};

// Column vectors.
class Transform {
  math::Matrix4x4 values_{{1.0, 0.0, 0.0, 0.0,
                          0.0, 1.0, 0.0, 0.0,
                          0.0, 0.0, 1.0, 0.0,
                          0.0, 0.0, 0.0, 1.0}};

public:
  constexpr double &operator()(std::size_t row, std::size_t column) {
    return values_[row, column];
  }

  constexpr double operator()(std::size_t row, std::size_t column) const {
    return values_[row, column];
  }
};

class Frame {
public:
  Rect rect;
  Transform transform;
};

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
  static constexpr math::Vec3 forward{{0.0, 0.0, -1.0}};
  Frame frame;
};

class Camera3D {
public:
  static constexpr math::Vec3 forward{{0.0, 0.0, -1.0}};
  Frame frame;
  Projection3D projection{PerspectiveProjection{}};
};
}; // namespace smodel
