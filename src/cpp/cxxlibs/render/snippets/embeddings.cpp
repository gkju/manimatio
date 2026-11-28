#include <cmath>
#include <filesystem>
#include <format>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>

import gfx;
import math;
import render;
import smodel;

int main(int argc, char **argv) try {
  const std::filesystem::path output = argc > 1 ? argv[1] : "build/frames/embeddings";
  smodel::Scene scene;
  smodel::Animator animator;
  auto seq = animator.subsequence();
  smodel::EmbeddedVector vec{1, 2, 3, 4, 5, 6, 7, 8};
  smodel::EmbeddingSet groups{vec};
  groups.use(seq);
  scene.add<smodel::EmbeddingVisualiser>(groups, [](int value) {
    auto source = gfx::typst(std::format(
        "#set text(fill: white, size: 14pt)\n"
        "#circle(radius: 12pt, inset: 0pt, fill: rgb(\"#439eaa\"), stroke: none)[#align(center + horizon)[{}]]",
        value));
    return smodel::SurfaceDesc{smodel::TypstDesc{source, {}, {smodel::FitHeight{0.64}}}, {smodel::Emission{}}};
  });
  for (std::size_t i = 0; i < vec.size(); ++i)
    vec.position(i) = math::Vec3{{double(i) - 3.5, 0, 0}};
  auto camera = smodel::default_camera();
  camera.frame.rect.size = math::Vec2{{9, 5}};
  scene.camera = camera;

  auto circle = [](double u) {
    const double angle = 2 * std::numbers::pi * u;
    return math::Vec3{{std::cos(angle), 0, std::sin(angle)}};
  };
  const auto ring = seq.anim(vec.morph(circle));
  auto guide = std::make_shared<smodel::TypstObj>(
      gfx::typst("#circle(radius: 1in, stroke: 2pt + rgb(\"#80b5ce\"), fill: none)"));
  guide->layout.sizing = smodel::FitHeight{2.0};
  scene.add(guide, ring.active);

  auto halves = vec.partition({smodel::cyclic_slice(6, 4), smodel::cyclic_slice(2, 4)}, groups);
  seq.anim(groups.push_away(2.45));
  seq.anim(groups.morph_children(circle));
  for (const auto &half : halves)
    half.partition({{0, 1}, {2, 3}}, groups);
  seq.anim(groups.push_away(1.05));
  seq.anim(groups.morph_children(circle));

  smodel::RenderOptions options;
  if (argc > 2 && std::string_view(argv[2]) == "--preview")
    options = {.width = 640, .height = 360, .samples_per_axis = 2, .fps = 8};
  animator.seek(seq.cursor());
  scene.render_still(output / "final.png", options);
  auto frames = scene.render_frames(animator, output, options);
  std::cout << "Wrote " << frames << " frames to " << output << '\n';
} catch (const std::exception &error) {
  std::cerr << error.what() << '\n';
  return 1;
}
