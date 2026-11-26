#include "graph_expr_fixture.hpp"
#include <utility>

import math;

ExprFixture make_expr_fixture() {
  math::Param<int> input{3};
  auto output = input + input;
  return {input.get_node(), output.get_node(),
          [input](int value) mutable { input.set(value); },
          [input](std::shared_ptr<math::ComputationNode<int>> source) mutable {
            input.track(math::Expr<int>{std::move(source)});
          },
          [input]() mutable { input.untrack(); }};
}

std::shared_ptr<math::ComputationNode<int>> compose_expr(
    std::shared_ptr<math::ComputationNode<int>> source) {
  return (math::Expr<int>{std::move(source)} + 1).get_node();
}
