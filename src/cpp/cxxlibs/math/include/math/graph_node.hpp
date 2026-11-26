#pragma once

#include <algorithm>
#include <math/node_desc.hpp>
#include <memory>
#include <optional>
#include <unordered_set>
#include <vector>

namespace math {

class GraphNode {
protected:
  mutable bool is_dirty = true;
  mutable std::vector<const GraphNode *> dependents;

  // Follow dependent edges for cycle checks without allocating child lists.
  bool reaches_dependent(const GraphNode *target_node) const {
    if (dependents.empty())
      return false;
    std::vector<const GraphNode *> pending_nodes = dependents;
    std::unordered_set<const GraphNode *> visited_nodes;
    while (!pending_nodes.empty()) {
      const auto *node = pending_nodes.back();
      pending_nodes.pop_back();
      if (node == target_node)
        return true;
      if (visited_nodes.insert(node).second)
        pending_nodes.insert(pending_nodes.end(), node->dependents.begin(),
                             node->dependents.end());
    }
    return false;
  }

public:
  GraphNode() = default;
  // Dependents borrow this address, so nodes must stay in place.
  GraphNode(const GraphNode &) = delete;
  GraphNode &operator=(const GraphNode &) = delete;
  GraphNode(GraphNode &&) = delete;
  GraphNode &operator=(GraphNode &&) = delete;
  virtual ~GraphNode() = default;
  // Operands in argument order; repeated inputs keep separate edges.
  virtual std::vector<std::shared_ptr<const GraphNode>> get_children() const = 0;
  virtual NodeType get_node_type() const = 0;
  virtual NodeDesc describe() const = 0;

  // Reverse edges borrow dependent nodes. Keep operands alive and detach before
  // destroying or rewiring their dependent. node_inputs.hpp handles fixed
  // operands, including null checks and rollback if registration throws.
  // Each successful add needs one remove, including repeated operands.
  void add_dependent(const GraphNode *dependent) const {
    dependents.push_back(dependent);
  }

  void remove_dependent(const GraphNode *dependent) const noexcept {
    if (auto edge = std::find(dependents.begin(), dependents.end(), dependent);
        edge != dependents.end())
      dependents.erase(edge);
  }

  void mark_dirty() const {
    // Dirty nodes have already invalidated their dependents.
    if (is_dirty)
      return;

    is_dirty = true;
    for (const auto *dependent : dependents)
      dependent->mark_dirty();
  }
};

template <typename T> class ComputationNode : public GraphNode {
protected:
  // Clean nodes have a value. Newly built nodes need no placeholder T.
  mutable std::optional<T> cached_value;

  virtual T compute() const = 0;

public:
  T evaluate() const {
    if (this->is_dirty) {
      cached_value.emplace(compute());
      this->is_dirty = false;
    }
    return *cached_value;
  }
};

} // namespace math
