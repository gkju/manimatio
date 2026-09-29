export module smodel:sobj.primitives;

import :sobj;

export namespace smodel {
class Circle final : public SObj {
public:
  static constexpr double radius = 1.0;
};

class Square final : public SObj {
public:
  static constexpr double edge_length = 2.0;
};
}; // namespace smodel
