#pragma once

#include <functional>
#include <math/graph_node.hpp>
#include <memory>

struct ExprFixture {
  std::shared_ptr<math::ComputationNode<int>> input;
  std::shared_ptr<math::ComputationNode<int>> output;
  std::function<void(int)> set_input;
  std::function<void(std::shared_ptr<math::ComputationNode<int>>)> track_input;
  std::function<void()> untrack_input;
};

ExprFixture make_expr_fixture();
std::shared_ptr<math::ComputationNode<int>> compose_expr(
    std::shared_ptr<math::ComputationNode<int>> source);
