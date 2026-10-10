module;

#include <memory>
#include <unordered_set>
#include <vector>

export module math:ast;
import :node_desc;

export namespace math {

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
  virtual ~GraphNode() = default;
  virtual std::vector<std::shared_ptr<const GraphNode>>
  get_children() const = 0;
  virtual NodeType get_node_type() const = 0;
  virtual NodeDesc describe() const = 0;

  void add_dependent(const GraphNode *dep) const { dependents.push_back(dep); }

  void remove_dependent(const GraphNode *dep) const {
    std::erase(dependents, dep);
  }

  void mark_dirty() const {
    if (is_dirty)
      return;

    is_dirty = true;
    for (const auto *parent : dependents) {
      parent->mark_dirty();
    }
  }
};

template <typename T> class ComputationNode : public GraphNode {
protected:
  mutable T cached_value{};

  virtual T compute() const = 0;

public:
  T evaluate() const {
    if (this->is_dirty) {
      cached_value = compute();
      this->is_dirty = false;
    }
    return cached_value;
  }
};

} // namespace math
