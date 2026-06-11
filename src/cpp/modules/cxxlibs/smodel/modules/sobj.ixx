module;

#include <algorithm>
#include <cmath>
#include <concepts>
#include <functional>
#include <memory>
#include <stduuid/uuid.h>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

export module smodel:sobj;

import :obj;

namespace impl {
class SObj {
  uuids::uuid id;
  ;
};
} // namespace impl

export namespace smodel {
using SObj = Obj<impl::SObj>;
};