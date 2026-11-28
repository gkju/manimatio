module;
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <stduuid/uuid.h>
#include <utility>
#include <variant>
#include <vector>

export module smodel:embedding;
import math;
import :animation;
import :util;

export namespace smodel {
template <typename T> class EmbeddingSet;

struct CyclicSlice {
  std::size_t first, count;
};
inline CyclicSlice cyclic_slice(std::size_t first, std::size_t count) { return {first, count}; }

// Membership lists keep the parent's order. A cyclic slice chooses its own first element.
class ElementSelection {
  std::variant<std::vector<std::size_t>, CyclicSlice> selection_;

public:
  ElementSelection(std::initializer_list<std::size_t> indices) : selection_(std::vector(indices)) {}
  ElementSelection(std::vector<std::size_t> indices) : selection_(std::move(indices)) {}
  ElementSelection(CyclicSlice slice) : selection_(slice) {}
  std::vector<std::size_t> indices(std::size_t size) const {
    if (const auto *members = std::get_if<std::vector<std::size_t>>(&selection_)) {
      auto ordered = *members;
      std::ranges::sort(ordered);
      return ordered;
    }
    const auto [first, count] = std::get<CyclicSlice>(selection_);
    if (count > size)
      throw std::invalid_argument("A cyclic slice may visit each element once");
    std::vector<std::size_t> ordered;
    if (count) {
      ordered.reserve(count);
      auto index = first % size;
      for (std::size_t i = 0; i < count; ++i) {
        ordered.push_back(index);
        if (++index == size)
          index = 0;
      }
    }
    return ordered;
  }
};

// A group indexes the same elements as the vector it was cut from.
template <typename T> class EmbeddedVector {
  friend class EmbeddingSet<T>;
  using Position = math::Expr<math::Vec3>;
  struct Element {
    T value;
    Position local;
    uuids::uuid id = generate_uuid();
  };
  struct Group {
    std::vector<std::size_t> indices;
    std::shared_ptr<const Group> parent;
    Position displacement{math::Vec3{}};
  };
  std::shared_ptr<std::vector<Element>> elements_;
  std::shared_ptr<Group> group_;
  Element &element(std::size_t i) const { return (*elements_)[group_->indices.at(i)]; }

  template <typename F> std::vector<Position> sample(F at_index) const {
    std::vector<Position> positions;
    positions.reserve(size());
    for (std::size_t i = 0; i < size(); ++i)
      positions.emplace_back(at_index(i));
    return positions;
  }

public:
  explicit EmbeddedVector(std::vector<T> values)
      : elements_(std::make_shared<std::vector<Element>>()), group_(std::make_shared<Group>()) {
    elements_->reserve(values.size());
    for (std::size_t i = 0; i < values.size(); ++i)
      elements_->push_back({std::move(values[i]), math::Vec3{{double(i), 0, 0}}});
    group_->indices.resize(values.size());
    std::iota(group_->indices.begin(), group_->indices.end(), 0uz);
  }
  EmbeddedVector(std::initializer_list<T> values) : EmbeddedVector(std::vector<T>(values)) {}
  bool operator==(const EmbeddedVector &other) const { return group_ == other.group_; }
  bool operator<(const EmbeddedVector &other) const { return group_ < other.group_; }
  std::size_t size() const { return group_->indices.size(); }
  const T &operator[](std::size_t i) const { return element(i).value; }
  const uuids::uuid &element_id(std::size_t i) const { return element(i).id; }
  Position &position(std::size_t i) { return element(i).local; }
  const Position &position(std::size_t i) const { return element(i).local; }

  // Each ancestor contributes one shared displacement to every member of the group.
  Position displacement() const {
    auto offset = group_->displacement;
    for (auto parent = group_->parent; parent; parent = parent->parent)
      offset = offset + parent->displacement;
    return offset;
  }
  Position world_position(std::size_t i) const { return position(i) + displacement(); }

  [[nodiscard]] Animation morph_to(std::vector<Position> targets, std::vector<Position> from = {}) const {
    if (targets.size() != size() || (!from.empty() && from.size() != size()))
      throw std::invalid_argument("A morph needs one position per element");
    return [view = *this, targets = std::move(targets), from = std::move(from)](const auto &clip) mutable {
      auto next = view.sample([&](std::size_t i) {
        const auto &old = view.position(i);
        return clip.morph(old, from.empty() ? old : from[i], targets[i]);
      });
      for (std::size_t i = 0; i < view.size(); ++i)
        view.position(i) = std::move(next[i]);
    };
  }
  template <typename Map> [[nodiscard]] Animation morph(Map map) const {
    return morph_to(sample([&](std::size_t i) { return map(double(i) / double(size())); }));
  }
  template <typename Map, std::ranges::input_range Coordinates>
  [[nodiscard]] Animation morph(Map map, Coordinates &&coordinates) const {
    std::vector<Position> targets;
    targets.reserve(size());
    for (const auto &coordinate : coordinates) {
      if (targets.size() == size())
        throw std::invalid_argument("Too many parameter coordinates for this morph");
      targets.emplace_back(map(coordinate));
    }
    return morph_to(std::move(targets));
  }
  template <typename Map> AnimationClip morph(Animator &animator, Map map) const {
    return animator.timeline.anim(morph(std::move(map)));
  }
  std::vector<EmbeddedVector> partition(const std::vector<ElementSelection> &parts, EmbeddingSet<T> &set) const {
    return set.partition(*this, parts, set.sequence());
  }
  std::vector<EmbeddedVector> partition(const std::vector<ElementSelection> &parts, EmbeddingSet<T> &set,
                                        const Sequence &sequence) const {
    return set.partition(*this, parts, sequence);
  }
};

template <typename T> class EmbeddingSet {
  friend class EmbeddedVector<T>;
  using View = EmbeddedVector<T>;
  using Group = typename View::Group;
  using Position = typename View::Position;
  struct Groups {
    View root;
    // Author in partition order and expose membership at any playback time.
    std::vector<View> leaves{root};
    math::Expr<std::set<View>> active{std::set<View>{root}};
    std::optional<Sequence> sequence;
  };
  std::shared_ptr<Groups> groups_;

  Sequence &sequence() {
    if (!groups_->sequence)
      throw std::logic_error("Bind the embedding set to a sequence or pass one to partition");
    return *groups_->sequence;
  }

  // Before a child's first motion its displacement is zero, so the final leaves
  // also describe the parent's placement when rendering an earlier time.
  std::vector<std::optional<Position>> placed_elements() const {
    std::vector<std::optional<Position>> positions(root().elements_->size());
    for (const auto &leaf : groups_->leaves) {
      const auto offset = leaf.displacement();
      for (const auto i : leaf.group_->indices)
        positions[i] = leaf.elements_->at(i).local + offset;
    }
    return positions;
  }

  std::vector<View> partition(const View &parent, const std::vector<ElementSelection> &parts,
                              const Sequence &seq) {
    const auto &leaves = groups_->leaves;
    const auto slot = std::find(leaves.begin(), leaves.end(), parent);
    if (slot == leaves.end())
      throw std::invalid_argument("Only an active group can be partitioned");
    const auto before = seq.before_cursor();
    std::vector<bool> seen(parent.size());
    std::vector<View> children;
    for (const auto &part : parts) {
      auto indices = part.indices(parent.size());
      if (indices.empty())
        throw std::invalid_argument("A partition child must have members");
      for (auto &i : indices) {
        if (i >= parent.size() || seen[i])
          throw std::invalid_argument("Partition indices must be in range and disjoint");
        seen[i] = true;
        i = parent.group_->indices[i];
      }
      auto child = parent;
      child.group_ = std::make_shared<Group>(std::move(indices), parent.group_);
      children.push_back(std::move(child));
    }
    if (std::ranges::find(seen, false) != seen.end())
      throw std::invalid_argument("A partition must cover its parent");
    std::vector<View> next(leaves.begin(), slot);
    next.insert(next.end(), children.begin(), children.end());
    next.insert(next.end(), slot + 1, leaves.end());
    groups_->active = math::select(before, groups_->active, std::set<View>(next.begin(), next.end()));
    groups_->leaves = std::move(next);
    return children;
  }

  // Sample every target before editing positions. A map may refer to another child.
  template <typename F> Animation animate_children(F action) const {
    return [set = *this, action = std::move(action)](const AnimationClip &clip) {
      std::vector<Animation> actions;
      for (const auto &leaf : set.groups_->leaves)
        actions.push_back(action(leaf));
      for (const auto &apply : actions)
        apply(clip);
    };
  }

  static Position push_direction(const Position &delta, std::size_t sibling, std::size_t siblings) {
    auto axis = [&](std::size_t i) { return math::make_intrinsic<math::IntrinsicOpType::ElementAt>(delta, i); };
    const auto length = math::hypot(math::hypot(axis(0), axis(1)), axis(2));
    const double angle = 2 * std::numbers::pi * double(sibling) / double(siblings);
    const math::Vec3 fallback{{std::cos(angle), 0, std::sin(angle)}};
    // Symmetric splits leave centroids equal up to rounding; normalising that noise picks arbitrary axes.
    return math::select(1e-9 < length, delta / length, fallback);
  }

  // Each leaf moves away from its parent's centroid. The root has no parent to leave.
  std::vector<std::optional<Position>> centroid_pushes(const math::Expr<double> &distance) const {
    const auto positions = placed_elements();
    std::map<const Group *, Position> centers;
    auto centroid = [&](const Group &group) {
      if (const auto it = centers.find(&group); it != centers.end())
        return it->second;
      // A balanced sum keeps a large group's expression tree shallow.
      auto sum = [&](this const auto &sum, std::span<const std::size_t> indices) -> Position {
        if (indices.size() == 1)
          return *positions[indices.front()];
        const auto half = indices.size() / 2;
        return sum(indices.first(half)) + sum(indices.subspan(half));
      };
      auto center = sum(group.indices) / double(group.indices.size());
      centers.emplace(&group, center);
      return center;
    };
    const auto &leaves = groups_->leaves;
    std::map<const Group *, std::size_t> siblings, placed;
    for (const auto &leaf : leaves)
      if (leaf != root())
        ++siblings[leaf.group_->parent.get()];
    std::vector<std::optional<Position>> pushes(leaves.size());
    for (std::size_t i = 0; i < leaves.size(); ++i) {
      if (leaves[i] == root())
        continue;
      const auto &group = *leaves[i].group_;
      const auto *parent = group.parent.get();
      const auto direction = push_direction(centroid(group) - centroid(*parent), placed[parent]++, siblings[parent]);
      pushes[i] = direction * distance;
    }
    return pushes;
  }

public:
  explicit EmbeddingSet(View root) : groups_(std::make_shared<Groups>(std::move(root))) {}
  void use(const Sequence &seq) { groups_->sequence.emplace(seq); }
  void use(const Animator &animator) { use(animator.timeline); }
  const View &root() const { return groups_->root; }
  math::Expr<std::set<View>> active() const { return groups_->active; }
  std::vector<Position> world_positions() const {
    const auto positions = placed_elements();
    return root().sample([&](std::size_t i) { return *positions[root().group_->indices[i]]; });
  }
  AnimationClip animate(const Animation &action,
                        std::chrono::duration<double> duration = std::chrono::seconds{1}) {
    return sequence().anim(action, duration);
  }

  template <typename Map> [[nodiscard]] Animation morphchildren(Map map) const {
    return animate_children([map = std::move(map)](const View &child) { return child.morph(map); });
  }
  template <typename Map, std::ranges::input_range Coordinates>
  [[nodiscard]] Animation morphchildren(Map map, Coordinates &&coordinates) const {
    auto samples = std::ranges::to<std::vector>(coordinates);
    return animate_children([map = std::move(map), samples = std::move(samples)](const View &child) {
      return child.morph(map, samples);
    });
  }

  // Explicit directions are used verbatim, so their lengths scale the distance per group.
  [[nodiscard]] Animation pushaway(math::Expr<double> distance = 1.0,
                                   std::vector<Position> directions = {}) const {
    return [set = *this, distance, directions = std::move(directions)](const AnimationClip &clip) {
      const auto &leaves = set.groups_->leaves;
      if (!directions.empty() && directions.size() != leaves.size())
        throw std::invalid_argument("Pushaway needs one direction per group");
      // Compute every push before moving a group: all centroids refer to the positions before this push.
      std::vector<std::optional<Position>> pushes;
      if (directions.empty())
        pushes = set.centroid_pushes(distance);
      else
        for (const auto &direction : directions)
          pushes.emplace_back(direction * distance);
      for (std::size_t i = 0; i < leaves.size(); ++i)
        if (pushes[i]) {
          auto &displacement = leaves[i].group_->displacement;
          displacement = clip.morph(displacement, displacement, displacement + *pushes[i]);
        }
    };
  }
};
} // namespace smodel
