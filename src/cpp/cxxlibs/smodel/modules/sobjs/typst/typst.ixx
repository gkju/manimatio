module;

#include <string>

export module smodel:sobj.typst;

import :sobj;
import :spatial;
import :transformable;

export namespace smodel {
class TypstObj final : public CapSet<TypstObj, Transform>,
                       public Transformable {};
} // namespace smodel
