#include <any>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <typeindex>

import math;
import smodel;

using namespace smodel;

struct Label {};
template <> struct smodel::CapabilityTraits<Label> {
  using value_type = std::string;
  static constexpr std::string_view name = "test.label";
};

namespace {
struct Environment : SObj {};

// Custom object logic supplies the same contract as Transformable.
struct MovingObject : CapSet<MovingObject, Transform> {
  math::Param<double> x{1};
  mutable int queries = 0;

  math::Expr<Transform> capability(std::type_identity<Transform>) const {
    ++queries;
    return Transform::translation(x, 0, 0);
  }
};
} // namespace

TEST_CASE("Capabilities can be inspected without querying their providers",
          "[smodel][capability]") {
  MovingObject moving;
  const SObj &object = moving;
  REQUIRE(object.has_capability<Transform>());
  REQUIRE(object.has_capability(CoreCapability::Transform));
  REQUIRE(object.has_capability("smodel.transform"));
  REQUIRE(object.core_capabilities().count() == 1);
  const auto descriptions = object.capabilities();
  REQUIRE(descriptions.size() == 1);
  REQUIRE(descriptions[0].name == "smodel.transform");
  REQUIRE(descriptions[0].value_type == typeid(math::Expr<Transform>));
  REQUIRE(moving.queries == 0);

  const auto transform = object.get_capability<Transform>();
  REQUIRE(transform);
  REQUIRE(moving.queries == 1);
  REQUIRE(transform->evaluate()[0, 3] == 1);
  moving.x = 3;
  REQUIRE(transform->evaluate()[0, 3] == 3);
  REQUIRE(moving.queries == 1);
  const auto named = object.get_capability("smodel.transform");
  REQUIRE(std::any_cast<math::Expr<Transform>>(*named).evaluate()[0, 3] == 3);
  const auto unknown =
      static_cast<CoreCapability>(object.core_capabilities().size());
  REQUIRE_FALSE(object.has_capability(unknown));
  REQUIRE_FALSE(object.get_capability(unknown));

  Environment environment;
  REQUIRE_FALSE(environment.has_capability<Transform>());
  REQUIRE_FALSE(environment.get_capability<Transform>());
  REQUIRE(environment.capabilities().empty());
}

TEST_CASE("Extension capabilities retain their declared type",
          "[smodel][capability]") {
  Environment object;
  std::string label = "sky";
  int queries = 0;
  object.provide_capability("test.label", [&] {
    ++queries;
    return label;
  });
  REQUIRE(object.has_capability<Label>());
  REQUIRE(object.capabilities()[0].value_type == typeid(std::string));
  REQUIRE(queries == 0);
  REQUIRE(object.get_capability<Label>() == "sky");
  label = "clouds";
  REQUIRE(object.get_capability<Label>() == "clouds");
  REQUIRE_FALSE(object.get_capability("test.absent"));

  object.provide_capability("test.label", [] { return std::string("new"); });
  REQUIRE(object.get_capability<Label>() == "new");
  REQUIRE_THROWS_AS(object.provide_capability("test.label", [] { return 1; }),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(
      object.provide_capability("smodel.transform", [] { return Transform{}; }),
      std::invalid_argument);
  REQUIRE_THROWS_AS(object.provide_capability("", [] { return 1; }),
                    std::invalid_argument);

  object.provide_capability({"test.broken", typeid(double)},
                            []() -> std::any { return 1; });
  REQUIRE_THROWS_AS(object.get_capability("test.broken"), std::logic_error);
}

TEST_CASE("Object transforms compose without evaluating their parameters",
          "[smodel][capability][transform]") {
  math::Param<double> x{3}, angle{0}, scale{2};
  int evaluations = 0;
  const auto tracked_x = math::apply(
      [&](double value) {
        ++evaluations;
        return value;
      },
      x);
  Circle circle;
  Circle &placed =
      circle.translate(tracked_x, 0, 0).rotate_z(angle).scale(scale);
  REQUIRE(&placed == &circle);
  const auto position = circle.to_global(LocalCoordinates{1, 0, 0});
  REQUIRE(evaluations == 0);
  REQUIRE(position.evaluate()[0] == 5);
  REQUIRE(evaluations == 1);

  x = 4;
  angle = std::numbers::pi / 2;
  scale = 3;
  const auto moved = position.evaluate();
  REQUIRE(moved[0] == Catch::Approx(4));
  REQUIRE(moved[1] == Catch::Approx(3));
  REQUIRE(evaluations == 2);

  TypstObj text;
  math::Param<math::Vec3> offset{math::Vec3{{1, 2, 3}}};
  text.translate(offset);
  const auto text_transform = *text.get_capability<Transform>();
  offset = math::Vec3{{4, 5, 6}};
  REQUIRE(text_transform.evaluate()[2, 3] == 6);
}

TEST_CASE("Extension callbacks retain state across queries and replacement",
          "[smodel][capability]") {
  Environment object;
  object.provide_capability("test.counter",
                            [next = 0]() mutable { return ++next; });
  REQUIRE(std::any_cast<int>(*object.get_capability("test.counter")) == 1);
  REQUIRE(std::any_cast<int>(*object.get_capability("test.counter")) == 2);
  object.provide_capability("test.label", [&object,
                                           label = std::string("old")] {
    object.provide_capability("test.label", [] { return std::string("new"); });
    return label;
  });
  REQUIRE(object.get_capability<Label>() == "old");
  REQUIRE(object.get_capability<Label>() == "new");
}

TEST_CASE("Parent transforms remain expression dependencies",
          "[smodel][capability][parenting]") {
  auto parent = std::make_shared<Circle>();
  auto child = std::make_shared<Square>();
  auto grandchild = std::make_shared<TypstObj>();
  math::Param<double> parent_x{10};
  parent->translate(parent_x, 0, 0).rotate_z(std::numbers::pi / 2);
  child->translate(2, 0, 0).set_parent(parent);
  grandchild->translate(3, 0, 0).set_parent(child);
  const auto world = grandchild->to_global(LocalCoordinates{});
  REQUIRE(world.evaluate()[0] == Catch::Approx(10));
  REQUIRE(world.evaluate()[1] == Catch::Approx(5));
  parent_x = 20;
  REQUIRE(world.evaluate()[0] == Catch::Approx(20));

  REQUIRE_THROWS_AS(parent->set_parent(grandchild), std::invalid_argument);
  REQUIRE_THROWS_AS(child->set_parent(child), std::invalid_argument);
  REQUIRE_THROWS_AS(child->set_parent(std::make_shared<Environment>()),
                    std::invalid_argument);
  REQUIRE(child->parent() == parent);
  REQUIRE_FALSE(parent->parent());

  child->set_parent(nullptr);
  REQUIRE(child->to_global(LocalCoordinates{}).evaluate()[0] == 2);
  // Existing descriptors retain the graph captured before reparenting.
  REQUIRE(world.evaluate()[0] == Catch::Approx(20));
  parent_x = 30;
  REQUIRE(world.evaluate()[0] == Catch::Approx(30));
}

TEST_CASE("Captured capabilities own their expressions, not their objects",
          "[smodel][capability][parenting]") {
  math::Param<double> x{1};
  math::Expr<Transform> captured{Transform{}};
  std::weak_ptr<Circle> parent_lifetime;
  {
    auto parent = std::make_shared<Circle>();
    parent_lifetime = parent;
    Square child;
    child.set_parent(parent);
    parent->translate(x, 0, 0);
    parent.reset();
    REQUIRE_FALSE(parent_lifetime.expired());
    captured = *child.get_capability<Transform>();
  }
  REQUIRE(parent_lifetime.expired());
  x = 7;
  REQUIRE(captured.evaluate()[0, 3] == 7);
}
