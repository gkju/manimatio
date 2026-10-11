module;

#include <stdexcept>
#include <string>

export module math:intrinsic;
import :node_desc;

export namespace math {
// CPU defaults live in :cpu_intrinsics; graph nodes only need this definition.
template <IntrinsicOpType Op, typename Signature> struct Intrinsic;

class UnsupportedIntrinsic : public std::runtime_error {
public:
  explicit UnsupportedIntrinsic(IntrinsicOpType op)
      : std::runtime_error("No CPU implementation for " +
                           std::string(intrinsic_name(op))) {}
};

} // namespace math
