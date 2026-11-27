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

export namespace smodel {
enum class CoreCapability : std::size_t { Transform, RenderDescription };

// Specialize this to give a named capability its C++ return type.
template <typename Capability> struct CapabilityTraits;

struct CapabilityDescription {
  std::string name;
  std::type_index value_type;
};

class SObj;
template <typename Derived, typename... Capabilities> class CapSet;
} // namespace smodel

namespace smodel::detail {
// CoreCapability values index these slots; update this when adding a core
// capability.
inline constexpr std::size_t core_capability_count = 2;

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
  using ExtensionMap = std::unordered_map<std::string, std::shared_ptr<Extension>>;
  std::unique_ptr<ExtensionMap> extensions_;

  template <typename, typename...> friend class CapSet;

  explicit SObj(const detail::CoreCapabilityTable &capabilities)
      : id(generate_uuid()), core_capabilities_(&capabilities) {}

  const detail::CoreCapabilityEntry *find_core(std::string_view name) const {
    for (const auto &entry : core_capabilities_->entries)
      if (entry.get && entry.description.name == name)
        return &entry;
    return nullptr;
  }

  std::shared_ptr<Extension> find_extension(std::string_view name) const {
    if (extensions_) {
      const auto it = extensions_->find(std::string(name));
      if (it != extensions_->end())
        return it->second;
    }
    return {};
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

  template <typename Self>
  Self &set_parent(this Self &self, std::shared_ptr<const SObj> parent) {
    auto &object = static_cast<SObj &>(self);
    for (auto ancestor = parent; ancestor; ancestor = ancestor->parent_) {
      if (ancestor.get() == &object)
        throw std::invalid_argument("Object parenting would create a cycle");
    }
    object.parent_ = std::move(parent);
    return self;
  }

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

  bool has_capability(std::string_view name) const { return find_core(name) || find_extension(name); }

  std::optional<std::any> get_capability(std::string_view name) const {
    if (const auto *entry = find_core(name))
      return entry->get(*this);
    // A callback may replace its registration while it is running.
    const auto provider = find_extension(name);
    if (!provider)
      return std::nullopt;
    auto value = provider->get();
    if (std::type_index(value.type()) != provider->value_type)
      throw std::logic_error("Capability provider returned the wrong type: " +
                             std::string(name));
    return value;
  }

  template <typename Capability> bool has_capability() const {
    using Traits = CapabilityTraits<Capability>;
    const auto value_type =
        std::type_index(typeid(typename Traits::value_type));
    if constexpr (requires { Traits::core; }) {
      return has_capability(Traits::core) &&
             core_capabilities_->entries[static_cast<std::size_t>(Traits::core)]
                     .description.value_type == value_type;
    } else {
      if (const auto *entry = find_core(Traits::name))
        return entry->description.value_type == value_type;
      const auto extension = find_extension(Traits::name);
      return extension && extension->value_type == value_type;
    }
  }

  template <typename Capability>
  auto get_capability() const
      -> std::optional<typename CapabilityTraits<Capability>::value_type> {
    using Traits = CapabilityTraits<Capability>;
    if (!has_capability<Capability>())
      return std::nullopt;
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

  // Listing never calls providers. Named extensions have no defined order.
  std::vector<CapabilityDescription> capabilities() const {
    std::vector<CapabilityDescription> descriptions;
    for (const auto &entry : core_capabilities_->entries)
      if (entry.get)
        descriptions.push_back(entry.description);
    if (extensions_)
      for (const auto &[name, extension] : *extensions_)
        descriptions.push_back({name, extension->value_type});
    return descriptions;
  }

  // The smodel.* prefix is reserved for core capabilities. Providers may capture
  // this because the object owns its providers and has a stable address.
  void provide_capability(CapabilityDescription description,
                          std::function<std::any()> provider) {
    if (description.name.empty() || description.name.starts_with("smodel."))
      throw std::invalid_argument("Extension capability needs a non-core name");
    if (!provider || description.value_type == typeid(void))
      throw std::invalid_argument("Capability needs a value type and provider");
    if (!extensions_)
      extensions_ = std::make_unique<ExtensionMap>();
    if (const auto existing = extensions_->find(description.name);
        existing != extensions_->end() && existing->second->value_type != description.value_type)
      throw std::invalid_argument("Cannot change a capability's value type");
    extensions_->insert_or_assign(std::move(description.name),
                                  std::make_shared<Extension>(description.value_type, std::move(provider)));
  }

  template <typename F>
    requires std::copy_constructible<F> && std::invocable<F &> &&
             std::copy_constructible<
                 std::remove_cvref_t<std::invoke_result_t<F &>>> &&
             (!std::same_as<std::remove_cvref_t<std::invoke_result_t<F &>>,
                            std::any>)
  void provide_capability(std::string name, F provider) {
    using Value = std::remove_cvref_t<std::invoke_result_t<F &>>;
    provide_capability({std::move(name), typeid(Value)},
                       std::function<std::any()>{std::move(provider)});
  }
};

inline SObj::~SObj() = default;

// Derived supplies capability(std::type_identity<C>) for each listed capability.
// SObj uses that list for both has_capability and get_capability.
template <typename Derived, typename... Capabilities>
class CapSet : public SObj {
public:
  template <typename Capability>
  static constexpr bool provides_capability =
      (std::same_as<Capability, Capabilities> || ...);

private:
  friend Derived;
  CapSet() : SObj(table()) {}

  static_assert(
      [] {
        std::array<bool, detail::core_capability_count> present{};
        for (const auto index :
             std::array<std::size_t, sizeof...(Capabilities)>{
                 static_cast<std::size_t>(
                     CapabilityTraits<Capabilities>::core)...}) {
          if (index >= present.size() || present[index])
            return false;
          present[index] = true;
        }
        return true;
      }(),
      "CapSet requires distinct, valid core capabilities");

  static const detail::CoreCapabilityTable &table() {
    static const auto capabilities = [] {
      detail::CoreCapabilityTable table;
      if constexpr (sizeof...(Capabilities) > 0) {
        auto add = [&]<typename Capability>() {
          using Traits = CapabilityTraits<Capability>;
          constexpr auto index = static_cast<std::size_t>(Traits::core);
          table.present.set(index);
          table.entries[index] = {
              {std::string(Traits::name), typeid(typename Traits::value_type)},
              [](const SObj &object) -> std::any {
                const auto &derived = static_cast<const Derived &>(object);
                using Value = decltype(derived.capability(
                    std::type_identity<Capability>{}));
                static_assert(
                    std::same_as<std::remove_cvref_t<Value>,
                                 typename Traits::value_type>,
                    "Capability provider must match its declared type");
                return derived.capability(std::type_identity<Capability>{});
              }};
        };
        (add.template operator()<Capabilities>(), ...);
      }
      return table;
    }();
    return capabilities;
  }
};
} // namespace smodel
