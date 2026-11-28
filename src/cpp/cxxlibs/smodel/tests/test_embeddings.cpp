#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <numbers>
#include <set>
#include <stdexcept>
#include <stduuid/uuid.h>
#include <variant>
#include <vector>

import math;
import smodel;

using namespace std::chrono_literals;
using math::Vec3;

TEST_CASE("Sequence clocks hold both endpoints and nested clips grow the export window", "[smodel][embedding]") {
  smodel::Animator anim;
  auto wait = [](const smodel::AnimationClip &) {};
  anim.timeline.anim(wait, 5s);
  auto seq = anim.subsequence();
  auto local = seq.t, absolute = seq.T;
  auto nested = seq.subsequence();
  auto clip = nested.anim(wait, 2s);
  REQUIRE(seq.cursor() == 7);
  REQUIRE(seq.duration.evaluate() == 2);
  for (const double time : {8., 6., 5., -1., 7.}) {
    anim.seek(time);
    const auto expected = time < 5 ? 5 : time > 7 ? 7 : time;
    REQUIRE(local.evaluate() == expected - 5);
    REQUIRE(absolute.evaluate() == expected);
    REQUIRE(seq.active.evaluate() == (5 <= time && time < 7));
    REQUIRE(clip.progress.evaluate() == (expected - 5) / 2);
  }
  auto sibling = anim.subsequence();
  REQUIRE_THROWS_AS(nested.anim(wait), std::logic_error);
  REQUIRE_THROWS_AS(seq.subsequence(), std::logic_error);
  REQUIRE_THROWS_AS(sibling.anim(wait, 0s), std::invalid_argument);
  REQUIRE_THROWS_AS(sibling.anim([](const auto &) { throw std::runtime_error("authoring"); }), std::runtime_error);
  REQUIRE_THROWS_AS(sibling.anim([&](const auto &) { anim.timeline.anim(wait); }), std::logic_error);
  REQUIRE(sibling.cursor() == 7);
  REQUIRE(anim.for_each_frame(1, [](auto) {}) == 7);
  anim.start = 5s;
  REQUIRE(anim.for_each_frame(1, [](auto) {}) == 2);
  anim.duration = 1s;
  REQUIRE(anim.for_each_frame(1, [](auto) {}) == 1);
}

TEST_CASE("A parametrisation authors one live expression per coordinate", "[smodel][embedding]") {
  smodel::Animator anim;
  smodel::EmbeddedVector vec{7, 7, 3, 4};
  REQUIRE(vec.element_id(0) != vec.element_id(1));
  REQUIRE(vec.position(3).evaluate()[0] == 3);
  math::Param<double> scale{2.};
  vec.position(0) = scale * Vec3{{1, 0, 0}};
  auto old = vec.position(0);
  auto seq = anim.subsequence();
  std::vector<double> samples;
  seq.anim(vec.morph([&](double u) {
    samples.push_back(u);
    return scale * Vec3{{0, 0, 1 + u}};
  }));
  REQUIRE(samples == std::vector<double>{0., 0.25, 0.5, 0.75});
  std::array coordinates{math::Vec2{{1, 2}}, math::Vec2{{3, 4}}, math::Vec2{{5, 6}}, math::Vec2{{7, 8}}};
  seq.anim(vec.morph([](math::Vec2 uv) { return Vec3{{uv[0], uv[1], 0}}; }, coordinates));
  scale = 4.;
  for (double time : {3., -2., 0.5, 1.5, 1.}) {
    anim.seek(time);
    const auto position = vec.position(0).evaluate();
    const double z = time < 0 || time >= 2 ? 0 : time <= 1 ? 4 * time : 4 * (2 - time);
    REQUIRE(position[2] == Catch::Approx(z));
  }
  REQUIRE(old.evaluate()[0] == 4);
  REQUIRE(samples.size() == 4);
}

TEST_CASE("An interrupted path can supply its start as a live expression", "[smodel][embedding]") {
  smodel::Animator anim;
  smodel::EmbeddedVector vec{0};
  math::Param speed{2.};
  const auto path = [&](const auto &t) { return Vec3{{1, 0, 0}} * (speed * t); };
  vec.position(0) = path(anim.t);
  anim.timeline.anim([](const auto &) {}, 2s);
  anim.timeline.anim(vec.morph_to({Vec3{}}, {path(2.)}));
  anim.seek(2.5);
  REQUIRE(vec.position(0).evaluate()[0] == 2);
  speed = 3.;
  REQUIRE(vec.position(0).evaluate()[0] == 3);
  anim.seek(1.);
  REQUIRE(vec.position(0).evaluate()[0] == 3);
}

TEST_CASE("Recursive partitions keep each element visible once and preserve group motion", "[smodel][embedding]") {
  smodel::Animator anim;
  auto seq = anim.subsequence();
  smodel::EmbeddedVector vec{7, 7, 4, 3, 2, 2, 1, 0};
  smodel::EmbeddingSet groups{vec};
  groups.use(seq);
  seq.anim([](const auto &) {});
  auto halves = vec.partition({{3, 1, 2, 0}, {7, 6, 4, 5}}, groups);
  REQUIRE(halves[0].element_id(0) == vec.element_id(0));
  REQUIRE(halves[0].element_id(1) == vec.element_id(1));
  REQUIRE(halves[0][1] == 7);
  auto circle = [](double u) {
    auto angle = 2 * std::numbers::pi * u;
    return Vec3{{std::cos(angle), 0, std::sin(angle)}};
  };
  seq.anim(groups.push_away(2.));
  seq.anim(groups.morph_children(circle));
  std::vector<smodel::EmbeddedVector<int>> pairs;
  for (const auto &half : halves) {
    auto children = half.partition({smodel::cyclic_slice(3, 2), {1, 2}}, groups);
    pairs.insert(pairs.end(), children.begin(), children.end());
  }
  REQUIRE(pairs[0].element_id(0) == vec.element_id(3));
  REQUIRE(pairs[0].element_id(1) == vec.element_id(0));
  const Vec3 up{{0, 0, 1}}, down{{0, 0, -1}};
  seq.anim(groups.push_away(1., {up, down, up, down}));
  seq.anim(groups.morph_children(circle));
  REQUIRE(seq.cursor() == 5.);
  const auto placed = groups.placed_positions();
  const auto membership = groups.active();
  std::map<uuids::uuid, math::Expr<Vec3>> markers;
  for (std::size_t i = 0; i < vec.size(); ++i)
    markers.emplace(vec.element_id(i), placed[i]);
  for (double t : {5., 2., -1., 3., 1., 4., 0.5, 1.5, 2.5}) {
    anim.seek(t);
    const auto active = membership.evaluate();
    REQUIRE(active.size() == (t < 1 ? 1 : t < 3 ? 2 : 4));
    std::set<uuids::uuid> visible;
    for (const auto &view : active)
      for (std::size_t j = 0; j < view.size(); ++j) {
        const auto id = view.element_id(j);
        REQUIRE(visible.insert(id).second);
        const auto p = view.world_position(j).evaluate(), rendered = markers.at(id).evaluate();
        REQUIRE(p[0] == Catch::Approx(rendered[0]).margin(1e-12));
        REQUIRE(p[2] == Catch::Approx(rendered[2]).margin(1e-12));
      }
    REQUIRE(visible.size() == vec.size());
  }
  anim.seek(1.5);
  REQUIRE(placed[0].evaluate()[0] == -1);
  REQUIRE(placed[4].evaluate()[0] == 5);
  anim.seek(3.);
  REQUIRE(placed[0].evaluate()[0] == -1);
  REQUIRE(placed[4].evaluate()[0] == 3);
  anim.seek(5.);
  REQUIRE(placed[0].evaluate()[0] == -3);
  REQUIRE(placed[0].evaluate()[2] == Catch::Approx(1.));
  REQUIRE(placed[4].evaluate()[0] == 1);
}

TEST_CASE("The visualiser places one marker per root element under that element's id", "[smodel][embedding]") {
  smodel::EmbeddedVector vec{5, 6, 7};
  smodel::EmbeddingSet groups{vec};
  smodel::EmbeddingVisualiser visualiser{groups};
  const auto description = visualiser.get_capability<smodel::RenderDescription>();
  REQUIRE(description);
  const auto &markers = std::get<std::vector<smodel::PlacedSurfaceDesc>>(*description);
  const auto placed = groups.placed_positions();
  REQUIRE(markers.size() == vec.size());
  for (std::size_t i = 0; i < vec.size(); ++i) {
    REQUIRE(markers[i].id == vec.element_id(i));
    REQUIRE(markers[i].placement.evaluate().translation_part()[0] == placed[i].evaluate()[0]);
  }
}

TEST_CASE("Invalid memberships leave the active groups and cursor intact", "[smodel][embedding]") {
  smodel::Animator anim;
  smodel::EmbeddedVector vec{1, 2};
  smodel::EmbeddingSet groups{vec};
  REQUIRE_THROWS_AS(vec.partition({{0}, {1}}, groups), std::logic_error);
  groups.use(anim);
  const auto before = groups.active().get_node();
  REQUIRE_THROWS_AS(vec.partition({{0}}, groups), std::invalid_argument);
  REQUIRE_THROWS_AS(vec.partition({{0, 1}, {1}}, groups), std::invalid_argument);
  REQUIRE_THROWS_AS(vec.partition({{0}, {2}}, groups), std::invalid_argument);
  REQUIRE_THROWS_AS(vec.partition({smodel::cyclic_slice(0, 3)}, groups), std::invalid_argument);
  REQUIRE(groups.active().get_node() == before);
  vec.position(0) = Vec3{};
  vec.position(1) = Vec3{};
  auto children = vec.partition({{0}, {1}}, groups);
  REQUIRE_THROWS_AS(vec.partition({{0, 1}}, groups), std::invalid_argument);
  REQUIRE_THROWS_AS(anim.timeline.anim(groups.push_away(1., {Vec3{}})), std::invalid_argument);
  REQUIRE(anim.timeline.cursor() == 0);
  math::Param distance{1.};
  anim.timeline.anim(groups.push_away(distance));
  anim.seek(1.);
  distance = 3.;
  REQUIRE(children[0].world_position(0).evaluate()[0] == 3.);
  REQUIRE(children[1].world_position(0).evaluate()[0] == -3.);
  anim.timeline.anim(groups.morph_children([](math::Vec2 uv) { return Vec3{{0, uv[0], uv[1]}}; },
                                           std::array{math::Vec2{{4, 5}}}));
  anim.seek(2.);
  REQUIRE(children[0].world_position(0).evaluate()[1] == 4.);
  REQUIRE(children[1].world_position(0).evaluate()[2] == Catch::Approx(5.));
}

TEST_CASE("push_away spreads coincident siblings and moves explicit directions verbatim", "[smodel][embedding]") {
  smodel::Animator anim;
  smodel::EmbeddedVector ring{0, 1, 2, 3, 4, 5, 6, 7};
  for (std::size_t i = 0; i < ring.size(); ++i) {
    const double angle = 2 * std::numbers::pi * double(i) / double(ring.size());
    ring.position(i) = Vec3{{std::cos(angle), 0, std::sin(angle)}};
  }
  smodel::EmbeddingSet groups{ring};
  groups.use(anim);
  // Every diametric pair shares the ring's centroid up to rounding.
  const auto pairs = ring.partition({{0, 4}, {2, 6}, {1, 5}, {3, 7}}, groups);
  anim.timeline.anim(groups.push_away(1.));
  anim.seek(1.);
  std::vector<Vec3> pushed;
  for (const auto &pair : pairs) {
    const auto offset = pair.displacement().evaluate();
    REQUIRE(std::hypot(offset[0], offset[1], offset[2]) == Catch::Approx(1));
    for (const auto &other : pushed)
      REQUIRE(std::hypot(offset[0] - other[0], offset[1] - other[1], offset[2] - other[2]) > 1);
    pushed.push_back(offset);
  }

  smodel::Animator later;
  smodel::EmbeddedVector two{0, 1};
  smodel::EmbeddingSet split{two};
  split.use(later);
  const auto halves = two.partition({{0}, {1}}, split);
  later.timeline.anim(split.push_away(1.5, {Vec3{{0, 0, 2}}, Vec3{}}));
  later.seek(1.);
  REQUIRE(halves[0].displacement().evaluate()[2] == 3);
  const auto still = halves[1].displacement().evaluate();
  REQUIRE(still[0] == 0);
  REQUIRE(still[1] == 0);
  REQUIRE(still[2] == 0);
}

TEST_CASE("Morph endpoints evaluate only the selected position and release captured roots",
          "[smodel][embedding]") {
  std::weak_ptr<const math::GraphNode> first, last;
  {
    smodel::Animator anim;
    smodel::EmbeddedVector vec{1};
    vec.position(0) = math::apply(
        [](double t) {
          if (t >= 1)
            throw std::domain_error("old path ended");
          return Vec3{};
        },
        anim.t);
    first = vec.position(0).get_node();
    auto target = math::apply(
        [](double t) {
          if (t <= 0)
            throw std::domain_error("target starts later");
          return Vec3{{t, 0, 0}};
        },
        anim.t);
    vec.morph(anim, [&](double u) {
      REQUIRE(u == 0);
      return target;
    });
    last = vec.position(0).get_node();
    for (double time : {0., 2., -2., 1.}) {
      anim.seek(time);
      REQUIRE(vec.position(0).evaluate()[0] == (time <= 0 ? 0 : time));
    }
  }
  REQUIRE(first.expired());
  REQUIRE(last.expired());
}
