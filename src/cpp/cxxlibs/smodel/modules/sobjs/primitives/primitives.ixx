export module smodel:sobj.primitives;

import :sobj;
import :spatial;
import :transformable;

export namespace smodel {
class Circle final : public CapSet<Circle, Transform>, public Transformable {
public:
  static constexpr double radius = 1.0;
};

class Square final : public CapSet<Square, Transform>, public Transformable {
public:
  static constexpr double edge_length = 2.0;
};
}; // namespace smodel
