#include <catch2/catch_test_macros.hpp>

import render;

TEST_CASE("Ray parameters do not assume a normalized direction",
          "[render][ray]") {
  const render::Ray ray{math::Vec3{{1, 2, 3}}, math::Vec3{{0, 0, -2}}};
  const auto point = ray.at(0.5);
  REQUIRE(point[0] == 1);
  REQUIRE(point[1] == 2);
  REQUIRE(point[2] == 2);
  REQUIRE(ray.at(0)[2] == ray.origin[2]);
}
