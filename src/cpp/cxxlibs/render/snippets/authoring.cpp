#include <chrono>
#include <filesystem>
#include <iostream>
#include <numbers>

import gfx;
import math;
import render;
import smodel;

int main(int argc, char **argv) try {
  using namespace std::chrono_literals;
  const std::filesystem::path output =
      argc > 1 ? argv[1] : "build/frames/authoring";
  math::Param<double> clock{0};
  smodel::Animator animation{clock};
  animation.duration = 2s;
  smodel::Scene scene;
  auto circle = scene.add_circle(0.65);
  circle->position[2] = math::sin(animation.t * std::numbers::pi) * 0.85;
  circle->material = smodel::Diffuse{smodel::SceneColor{0.2f, 0.7f, 1.0f}};

  // Reserve space for the seconds so the equation and unit stay still.
  auto caption = scene.add_typst(gfx::typst(384,
                                           "#set text(fill: white)\n"
                                           "$t = #box(width: 1.4em)[${:.1f}$]$ s",
                                           animation.t));
  caption->position[2] = -1.8;
  caption->layout.sizing = smodel::FitHeight{0.32};

  animation.seek(0.5);
  scene.render_still(output / "poster.png");
  const auto count = scene.render_frames(animation, output, {.fps = 12});
  std::cout << "Wrote the poster and " << count << " EXR frames to " << output
            << '\n';
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
