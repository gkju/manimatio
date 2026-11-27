#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <math/graph_node.hpp>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace math {

// Own a node's fixed operands and register the owner as their dependent.
// Destruction removes those reverse edges before releasing the operands.
template <typename... Args> class NodeInputs {
  std::tuple<std::shared_ptr<ComputationNode<Args>>...> nodes;
  const GraphNode *owner;

public:
  NodeInputs(const GraphNode *owner,
             std::tuple<std::shared_ptr<ComputationNode<Args>>...> nodes)
      : nodes(std::move(nodes)), owner(owner) {
    if (!owner)
      throw std::invalid_argument("Null expression owner");
    std::apply(
        [&](const auto &...node) {
          if (!(static_cast<bool>(node) && ...))
            throw std::invalid_argument("Null expression operand");
          const std::array<const GraphNode *, sizeof...(Args)> operands{
              node.get()...};
          std::size_t registered_edges = 0;
          try {
            for (const auto *operand : operands) {
              operand->add_dependent(owner);
              ++registered_edges;
            }
          } catch (...) {
            // Other members may already own edges to the same operands.
            while (registered_edges)
              operands[--registered_edges]->remove_dependent(owner);
            throw;
          }
        },
        this->nodes);
  }
  NodeInputs(const NodeInputs &) = delete;
  NodeInputs &operator=(const NodeInputs &) = delete;
  ~NodeInputs() {
    std::apply(
        [&](const auto &...node) { (node->remove_dependent(owner), ...); },
        nodes);
  }
  auto children() const {
    return std::apply(
        [](const auto &...node) {
          return std::vector<std::shared_ptr<const GraphNode>>{node...};
        },
        nodes);
  }
  template <std::size_t I> auto evaluate() const { return std::get<I>(nodes)->evaluate(); }
  template <typename F> auto evaluate(F &&function) const {
    return std::apply(
        [&](const auto &...node) {
          return std::invoke(std::forward<F>(function), node->evaluate()...);
        },
        nodes);
  }
};

} // namespace math
