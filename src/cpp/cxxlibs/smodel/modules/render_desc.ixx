module;

#include <algorithm>
#include <cmath>
#include <concepts>
#include <functional>
#include <memory>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

export module smodel:render_desc;

export import math;
import :obj;

export namespace smodel {
struct SdfRenderDesc {
  math::Expr<double> expr;
};

using render_desc_t = std::variant<SdfRenderDesc>;

}; // namespace smodel
