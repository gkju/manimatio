module;

#include <stduuid/uuid.h>

#include <any>
#include <array>
#include <bitset>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeindex>
#include <unordered_map>
#include <utility>
#include <vector>

export module smodel:sobj;

import :util;
import :spatial;
import math;

export namespace smodel {
enum class CoreCapability : std::size_t { Transform };

// Specialize for a named capability's return type, independently of its
// provider.
template <typename Capability> struct CapabilityTraits;

template <> struct CapabilityTraits<Transform> {
  using value_type = math::Expr<Transform>;
  static constexpr std::string_view name = "smodel.transform";
  static constexpr auto core = CoreCapability::Transform;
};

struct CapabilityDescription {
  std::string name;
  std::type_index value_type;
};

class SObj;
class Transformable;
template <typename Derived, typename... Capabilities> class CapSet;
} // namespace smodel

namespace smodel::detail {
// CoreCapability values index these slots; update this when adding a core
// capability.
inline constexpr std::size_t core_capability_count = 1;

struct CoreCapabilityEntry {
  CapabilityDescription description{"", typeid(void)};
  std::any (*get)(const SObj &) = nullptr;
};

// Shared by every instance of a concrete object type.
struct CoreCapabilityTable {
  std::bitset<core_capability_count> present;
  std::array<CoreCapabilityEntry, core_capability_count> entries;
};

inline const CoreCapabilityTable empty_capabilities{};
} // namespace smodel::detail

export namespace smodel {
class SObj {
  uuids::uuid id;
  const detail::CoreCapabilityTable *core_capabilities_;
  // Children retain their parents; parents do not own children.
  std::shared_ptr<const SObj> parent_;

  struct Extension {
    std::type_index value_type;
    std::function<std::any()> get;
  };
  std::unordered_map<std::string, std::shared_ptr<Extension>> extensions_;

  template <typename, typename...> friend class CapSet;
  friend class Transformable;

  explicit SObj(const detail::CoreCapabilityTable &capabilities)
      : id(generate_uuid()), core_capabilities_(&capabilities) {}

  const detail::CoreCapabilityEntry *find_core(std::string_view name) const {
    for (const auto &entry : core_capabilities_->entries)
      if (entry.get && entry.description.name == name)
        return &entry;
    return nullptr;
  }

  void set_parent_link(std::shared_ptr<const SObj> parent) {
    if (parent && !parent->has_capability<Transform>())
      throw std::invalid_argument("Parent has no transform capability");
    for (auto ancestor = parent; ancestor; ancestor = ancestor->parent_) {
      if (ancestor.get() == this)
        throw std::invalid_argument("Object parenting would create a cycle");
    }
    parent_ = std::move(parent);
  }

public:
  SObj() : SObj(detail::empty_capabilities) {}
  SObj(const SObj &) = delete;
  SObj(SObj &&) = delete;
  SObj &operator=(const SObj &) = delete;
  SObj &operator=(SObj &&) = delete;
  virtual ~SObj() = 0;

  const uuids::uuid &get_id() const { return id; }
  std::shared_ptr<const SObj> parent() const { return parent_; }

  auto core_capabilities() const { return core_capabilities_->present; }

  bool has_capability(CoreCapability capability) const {
    const auto index = static_cast<std::size_t>(capability);
    return index < detail::core_capability_count &&
           core_capabilities_->present.test(index);
  }

  std::optional<std::any> get_capability(CoreCapability capability) const {
    if (!has_capability(capability))
      return std::nullopt;
    return core_capabilities_->entries[static_cast<std::size_t>(capability)]
        .get(*this);
  }

  bool has_capability(std::string_view name) const {
    return find_core(name) || extensions_.contains(std::string(name));
  }

  std::optional<std::any> get_capability(std::string_view name) const {
    if (const auto *entry = find_core(name))
      return entry->get(*this);
    const auto extension = extensions_.find(std::string(name));
    if (extension == extensions_.end())
      return std::nullopt;
    // A callback may replace its registration while it is running.
    const auto provider = extension->second;
    auto value = provider->get();
    if (std::type_index(value.type()) != provider->value_type)
      throw std::logic_error("Capability provider returned the wrong type: " +
                             std::string(name));
    return value;
  }

  template <typename Capability> bool has_capability() const {
    using Traits = CapabilityTraits<Capability>;
    if constexpr (requires { Traits::core; })
      return has_capability(Traits::core);
    else
      return has_capability(Traits::name);
  }

  template <typename Capability>
  auto get_capability() const
      -> std::optional<typename CapabilityTraits<Capability>::value_type> {
    using Traits = CapabilityTraits<Capability>;
    auto value = [&] {
      if constexpr (requires { Traits::core; })
        return get_capability(Traits::core);
      else
        return get_capability(Traits::name);
    }();
    if (!value)
      return std::nullopt;
    return std::any_cast<typename Traits::value_type>(std::move(*value));
  }

  // Listing capabilities never calls a provider or evaluates an expression.
  std::vector<CapabilityDescription> capabilities() const {
    std::vector<CapabilityDescription> descriptions;
    for (const auto &entry : core_capabilities_->entries)
      if (entry.get)
        descriptions.push_back(entry.description);
    for (const auto &[name, extension] : extensions_)
      descriptions.push_back({name, extension->value_type});
    return descriptions;
  }

  // Runtime extension point; the smodel.* names belong to the fixed core slots.
  // Providers may capture this: objects cannot move, and own their providers.
  void provide_capability(CapabilityDescription description,
                          std::function<std::any()> provider) {
    if (description.name.empty() || description.name.starts_with("smodel."))
      throw std::invalid_argument("Extension capability needs a non-core name");
    if (!provider || description.value_type == typeid(void))
      throw std::invalid_argument("Capability needs a value type and provider");
    if (const auto existing = extensions_.find(description.name);
        existing != extensions_.end() &&
        existing->second->value_type != description.value_type)
      throw std::invalid_argument("Cannot change a capability's value type");
    extensions_.insert_or_assign(
        std::move(description.name),
        std::make_shared<Extension>(description.value_type,
                                    std::move(provider)));
  }

  template <typename F>
    requires std::copy_constructible<F> && std::invocable<F &> &&
             std::copy_constructible<
                 std::remove_cvref_t<std::invoke_result_t<F &>>>
  void provide_capability(std::string name, F provider) {
    using Value = std::remove_cvref_t<std::invoke_result_t<F &>>;
    provide_capability({std::move(name), typeid(Value)},
                       [provider = std::move(provider)]() mutable -> std::any {
                         return std::invoke(provider);
                       });
  }
};

inline SObj::~SObj() = default;

// Concrete objects inherit this; scene consumers query them through SObj.
// Derived supplies capability(std::type_identity<C>) for each C.
// The mask and getter table come from the same list, with no virtual query.
template <typename Derived, typename... Capabilities>
class CapSet : public SObj {
  friend Derived;
  CapSet() : SObj(table()) {}

  static const detail::CoreCapabilityTable &table() {
    static const auto capabilities = [] {
      detail::CoreCapabilityTable table;
      auto add = [&]<typename Capability>() {
        using Traits = CapabilityTraits<Capability>;
        constexpr auto index = static_cast<std::size_t>(Traits::core);
        static_assert(index < detail::core_capability_count);
        if (table.present.test(index))
          throw std::logic_error("Duplicate core capability in CapSet");
        table.present.set(index);
        table.entries[index] = {
            {std::string(Traits::name), typeid(typename Traits::value_type)},
            [](const SObj &object) -> std::any {
              const auto &derived = static_cast<const Derived &>(object);
              using Value = decltype(derived.capability(
                  std::type_identity<Capability>{}));
              static_assert(std::same_as<std::remove_cvref_t<Value>,
                                         typename Traits::value_type>,
                            "Capability provider must match its declared type");
              return derived.capability(std::type_identity<Capability>{});
            }};
      };
      (add.template operator()<Capabilities>(), ...);
      return table;
    }();
    return capabilities;
  }
};
} // namespace smodel
