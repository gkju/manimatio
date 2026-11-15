module;

#include <math/node_inputs.hpp>

export module math:ast;
import :node_desc;

export namespace math {
// Re-export the header definitions so includes and imports use the same nodes.
using ::math::ComputationNode;
using ::math::GraphNode;
using ::math::NodeInputs;
} // namespace math
