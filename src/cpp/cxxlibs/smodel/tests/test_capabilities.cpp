#include <any>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <functional>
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
struct Environment : CapSet<Environment> {};
struct UnregisteredTransform : SObj, Transformable {};

template <typename T>
concept CanTranslate = requires(T &object) { object.translate(1, 2, 3); };

template <typename T>
concept CanScaleAxes = requires(T &object) { object.scale(2, 1, 1); };

template <typename T>
concept CanReadWorldTransform =
    requires(const T &object) { object.world_transform(); };

template <typename F>
concept InferredCapabilityProvider = requires(SObj &object, F callback) {
  object.provide_capability(std::string{"test.value"}, callback);
};

// Custom object logic supplies the same contract as Transformable.
struct MovingObject : CapSet<MovingObject, Transform> {
  math::Param<double> x{1};
  mutable int queries = 0;

  TransformFrames capability(std::type_identity<Transform>) const {
    ++queries;
    return transform_frames(*this, Transform::translation(x, 0, 0));
  }
};

struct MemberTransformObject : CapSet<MemberTransformObject, Transform> {
  Transformable placement;

  TransformFrames capability(std::type_identity<Transform>) const {
    return placement.frames(*this);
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
  REQUIRE(descriptions[0].value_type == typeid(TransformFrames));
  REQUIRE(moving.queries == 0);

  const auto transform = object.get_capability<Transform>();
  REQUIRE(transform);
  REQUIRE(moving.queries == 1);
  REQUIRE(transform->world_transform().evaluate()[0, 3] == 1);
  REQUIRE(transform->local_transform().get_node() ==
          transform->world_transform().get_node());
  const auto parent_world = transform->parent_world_transform().evaluate();
  for (std::size_t row = 0; row < 4; ++row)
    for (std::size_t column = 0; column < 4; ++column)
      REQUIRE(parent_world[row, column] == (row == column ? 1 : 0));
  moving.x = 3;
  REQUIRE(transform->local_transform().evaluate()[0, 3] == 3);
  REQUIRE(transform->world_transform().evaluate()[0, 3] == 3);
  REQUIRE(moving.queries == 1);
  const auto named = object.get_capability("smodel.transform");
  REQUIRE(std::any_cast<TransformFrames>(*named)
              .world_transform()
              .evaluate()[0, 3] == 3);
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

TEST_CASE("Typed capability lookup checks the registered return type",
          "[smodel][capability]") {
  Environment object;
  int queries = 0;
  object.provide_capability("test.label", [&] {
    ++queries;
    return 7;
  });
  REQUIRE(object.has_capability("test.label"));
  REQUIRE_FALSE(object.has_capability<Label>());
  REQUIRE_FALSE(object.get_capability<Label>());
  REQUIRE(queries == 0);
  REQUIRE(std::any_cast<int>(*object.get_capability("test.label")) == 7);
  REQUIRE(queries == 1);
}

TEST_CASE("Empty providers are rejected without changing capabilities",
          "[smodel][capability]") {
  Environment object;
  const std::function<int()> empty;
  int (*null_function)() = nullptr;
  REQUIRE_THROWS_AS(object.provide_capability("test.empty", empty),
                    std::invalid_argument);
  REQUIRE_THROWS_AS(object.provide_capability("test.null", null_function),
                    std::invalid_argument);
  REQUIRE(object.capabilities().empty());

  object.provide_capability("test.value", +[] { return 7; });
  REQUIRE_THROWS_AS(object.provide_capability("test.value", empty),
                    std::invalid_argument);
  REQUIRE(std::any_cast<int>(*object.get_capability("test.value")) == 7);
}

TEST_CASE("Type-erased providers require an explicit capability description",
          "[smodel][capability]") {
  const auto provider = []() -> std::any { return std::string{"sky"}; };
  STATIC_REQUIRE_FALSE(InferredCapabilityProvider<decltype(provider)>);
  STATIC_REQUIRE(InferredCapabilityProvider<decltype([] { return 1; })>);

  Environment object;
  object.provide_capability({"test.label", typeid(std::string)}, provider);
  REQUIRE(object.has_capability<Label>());
  REQUIRE(object.get_capability<Label>() == "sky");
}

TEST_CASE("Transform authoring requires registration on scene objects",
          "[smodel][capability][transform]") {
  STATIC_REQUIRE(CanTranslate<Circle>);
  STATIC_REQUIRE(CanTranslate<Transformable>);
  STATIC_REQUIRE_FALSE(CanTranslate<UnregisteredTransform>);
  STATIC_REQUIRE(CanScaleAxes<Transformable>);
  STATIC_REQUIRE_FALSE(CanScaleAxes<UnregisteredTransform>);
  STATIC_REQUIRE(CanReadWorldTransform<Circle>);
  STATIC_REQUIRE_FALSE(CanReadWorldTransform<UnregisteredTransform>);
  STATIC_REQUIRE_FALSE(CanReadWorldTransform<Transformable>);
  STATIC_REQUIRE_FALSE(Environment::provides_capability<Transform>);
  STATIC_REQUIRE(Circle::provides_capability<Transform>);
  STATIC_REQUIRE(std::is_final_v<TypstObj>);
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
  const auto text_transform =
      text.get_capability<Transform>()->world_transform();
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

TEST_CASE("Literal transform authoring retains expression products",
          "[smodel][capability][transform]") {
  Circle circle;
  circle.translate(1, 0, 0).translate(2, 0, 0);
  const auto local = circle.local_transform();
  REQUIRE(local.get_node()->get_node_type() == math::NodeType::IntrinsicOp);
  REQUIRE(local.evaluate()[0, 3] == 3);

  circle.rotate_z(std::numbers::pi / 2).scale(2);
  const auto point = circle.to_global(LocalCoordinates{1, 0, 0}).evaluate();
  REQUIRE(point[0] == Catch::Approx(3));
  REQUIRE(point[1] == Catch::Approx(2));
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
  const auto frames = *grandchild->get_capability<Transform>();
  const auto world = frames.to_global(LocalCoordinates{});
  REQUIRE(frames.local_transform().evaluate()[0, 3] == 3);
  REQUIRE(frames.parent_world_transform().evaluate()[1, 3] == Catch::Approx(2));
  REQUIRE(grandchild->local_transform().evaluate()[0, 3] == 3);
  REQUIRE(grandchild->parent_world_transform().evaluate()[1, 3] ==
          Catch::Approx(2));
  REQUIRE(grandchild->world_transform().evaluate()[1, 3] == Catch::Approx(5));
  REQUIRE(world.evaluate()[0] == Catch::Approx(10));
  REQUIRE(world.evaluate()[1] == Catch::Approx(5));
  parent_x = 20;
  REQUIRE(world.evaluate()[0] == Catch::Approx(20));
  REQUIRE(frames.parent_world_transform().evaluate()[0, 3] ==
          Catch::Approx(20));
  REQUIRE(frames.local_transform().evaluate()[0, 3] == 3);
  const auto roundtrip = frames.to_local(world).evaluate();
  for (std::size_t axis = 0; axis < 3; ++axis)
    REQUIRE(roundtrip[axis] == Catch::Approx(0).margin(1e-12));

  REQUIRE_THROWS_AS(parent->set_parent(grandchild), std::invalid_argument);
  REQUIRE_THROWS_AS(child->set_parent(child), std::invalid_argument);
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
  TransformFrames captured{Transform{}};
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
  REQUIRE(captured.world_transform().evaluate()[0, 3] == 7);
  REQUIRE(captured.parent_world_transform().evaluate()[0, 3] == 7);
  REQUIRE(captured.local_transform().evaluate()[0, 3] == 0);
}

TEST_CASE("Transforms skip parents without a transform capability",
          "[smodel][capability][parenting]") {
  math::Param<double> root_x{10};
  auto root = std::make_shared<Circle>();
  root->translate(root_x, 0, 0).rotate_z(std::numbers::pi / 2);
  auto upper_group = std::make_shared<Environment>();
  upper_group->set_parent(root);
  auto parent = std::make_shared<MovingObject>();
  parent->x = 2;
  parent->set_parent(upper_group);
  auto first_group = std::make_shared<Environment>();
  auto second_group = std::make_shared<Environment>();
  first_group->set_parent(parent);
  second_group->set_parent(first_group);
  auto child = std::make_shared<Square>();
  child->translate(3, 0, 0).set_parent(second_group);

  const auto frames = *child->get_capability<Transform>();
  REQUIRE(child->parent() == second_group);
  REQUIRE_FALSE(second_group->get_capability<Transform>());
  REQUIRE_FALSE(first_group->has_capability<Transform>());
  REQUIRE(parent->queries == 1);
  REQUIRE(frames.local_transform().evaluate()[0, 3] == 3);
  REQUIRE(frames.parent_world_transform().evaluate()[0, 3] ==
          Catch::Approx(10));
  REQUIRE(frames.parent_world_transform().evaluate()[1, 3] == Catch::Approx(2));
  const auto world = frames.to_global(LocalCoordinates{});
  REQUIRE(world.evaluate()[0] == Catch::Approx(10));
  REQUIRE(world.evaluate()[1] == Catch::Approx(5));

  root_x = 20;
  parent->x = 4;
  REQUIRE(world.evaluate()[0] == Catch::Approx(20));
  REQUIRE(world.evaluate()[1] == Catch::Approx(7));
  REQUIRE(parent->queries == 1);
  REQUIRE_THROWS_AS(root->set_parent(child), std::invalid_argument);
  REQUIRE_FALSE(root->parent());

  auto other_root = std::make_shared<Circle>();
  other_root->translate(30, 0, 0);
  second_group->set_parent(other_root);
  const auto reparented = *child->get_capability<Transform>();
  REQUIRE(reparented.world_transform().evaluate()[0, 3] == 33);
  REQUIRE(reparented.world_transform().evaluate()[1, 3] == 0);
  REQUIRE(world.evaluate()[0] == Catch::Approx(20));
  root_x = 40;
  REQUIRE(world.evaluate()[0] == Catch::Approx(40));
}

TEST_CASE("An ancestry without transforms uses an identity parent frame",
          "[smodel][capability][parenting]") {
  auto root = std::make_shared<Environment>();
  auto group = std::make_shared<Environment>();
  group->set_parent(root);
  MemberTransformObject child;
  child.placement.translate(1, 2, 3);
  child.set_parent(group);
  const auto frames = *child.get_capability<Transform>();
  REQUIRE(frames.world_transform().get_node() ==
          frames.local_transform().get_node());
  REQUIRE(frames.world_transform().evaluate()[0, 3] == 1);
  const auto parent_world = frames.parent_world_transform().evaluate();
  for (std::size_t row = 0; row < 4; ++row)
    for (std::size_t column = 0; column < 4; ++column)
      REQUIRE(parent_world[row, column] == (row == column ? 1 : 0));

  REQUIRE_THROWS_AS(root->set_parent(group), std::invalid_argument);
  REQUIRE_THROWS_AS(group->set_parent(group), std::invalid_argument);
  REQUIRE_FALSE(root->parent());
  REQUIRE(group->parent() == root);
  group->set_parent(nullptr);
  REQUIRE_FALSE(group->parent());
  REQUIRE(
      child.get_capability<Transform>()->world_transform().evaluate()[0, 3] ==
      1);
}

TEST_CASE("Member transform providers expose every frame through SObj",
          "[smodel][capability][parenting]") {
  STATIC_REQUIRE_FALSE(std::is_base_of_v<Transformable, MemberTransformObject>);
  auto parent = std::make_shared<MovingObject>();
  math::Param<double> child_x{2};
  math::Param<double> width{2};
  MemberTransformObject child;
  child.placement.translate(child_x, 0, 0).scale(width, 1, 0.5);
  SObj &object = child;
  object.set_parent(parent);
  const auto frames = *object.get_capability<Transform>();
  REQUIRE(frames.local_transform().evaluate()[0, 3] == 2);
  REQUIRE(frames.parent_world_transform().evaluate()[0, 3] == 1);
  REQUIRE(frames.world_transform().evaluate()[0, 3] == 3);
  REQUIRE(frames.world_transform().evaluate()[0, 0] == 2);
  REQUIRE(frames.world_transform().evaluate()[2, 2] == 0.5);
  width = 3;
  REQUIRE(frames.world_transform().evaluate()[0, 0] == 3);
  parent->x = 10;
  child_x = 4;
  REQUIRE(frames.local_transform().evaluate()[0, 3] == 4);
  REQUIRE(frames.parent_world_transform().evaluate()[0, 3] == 10);
  REQUIRE(frames.world_transform().evaluate()[0, 3] == 14);

  object.set_parent(nullptr);
  const auto detached = *object.get_capability<Transform>();
  REQUIRE(detached.local_transform().get_node() ==
          detached.world_transform().get_node());
  REQUIRE(detached.world_transform().evaluate()[0, 3] == 4);
  REQUIRE(frames.world_transform().evaluate()[0, 3] == 14);
}

TEST_CASE("Transform setters retain Expr and Param components",
          "[smodel][capability][transform]") {
  auto parent = std::make_shared<Circle>();
  parent->translate(3, 0, 0);
  Circle object;
  math::Param<double> x{7}, y{2}, z{1};
  object.set_transform(Transform::translation(x, 2 * y, z));
  object.set_parent(parent);
  const auto local = object.local_transform();
  const auto parent_world = object.parent_world_transform();
  const auto world = object.world_transform();
  REQUIRE(local.evaluate()[0, 3] == 7);
  REQUIRE(parent_world.evaluate()[0, 3] == 3);
  REQUIRE(world.evaluate()[0, 3] == 10);
  REQUIRE(world.evaluate()[1, 3] == 4);
  REQUIRE(world.evaluate()[2, 3] == 1);
  x = 8;
  y = 5;
  z = -2;
  REQUIRE(local.evaluate()[0, 3] == 8);
  REQUIRE(world.evaluate()[0, 3] == 11);
  REQUIRE(world.evaluate()[1, 3] == 10);
  REQUIRE(world.evaluate()[2, 3] == -2);
  REQUIRE(object.to_global(LocalCoordinates{}).evaluate()[0] == 11);

  object.translate(50, 0, 0);
  REQUIRE(object.local_transform().evaluate()[0, 3] == 58);
  REQUIRE(object.world_transform().evaluate()[0, 3] == 61);
  REQUIRE(world.evaluate()[0, 3] == 11);

  object.set_transform(Transform::translation(y, z, x));
  const auto updated = *object.get_capability<Transform>();
  REQUIRE(updated.local_transform().get_node() ==
          object.local_transform().get_node());
  REQUIRE(object.world_transform().evaluate()[0, 3] == 8);
  REQUIRE(updated.world_transform().evaluate()[0, 3] == 8);
  y = 9;
  REQUIRE(updated.world_transform().evaluate()[0, 3] == 12);
}

TEST_CASE("Transform frames remain available when a parent has zero scale",
          "[smodel][capability][transform]") {
  auto parent = std::make_shared<Circle>();
  parent->scale(0);
  Square child;
  child.set_parent(parent).translate(1, 2, 3);
  const auto frames = *child.get_capability<Transform>();
  REQUIRE(frames.local_transform().evaluate()[0, 3] == 1);
  REQUIRE(frames.parent_world_transform().evaluate()[0, 0] == 0);
  REQUIRE(frames.world_transform().evaluate()[0, 3] == 0);
  const auto local = frames.to_local(GlobalCoordinates{});
  REQUIRE_THROWS_AS(local.evaluate(), std::domain_error);
}
