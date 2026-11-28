module;
#include <cstddef>
#include <filesystem>
#include <format>

// Scene's render methods live here so only this implementation imports render.
module smodel;
import render;

namespace smodel {
void Scene::renderFrame(const std::filesystem::path &file,
                        const RenderOptions &options) const {
  render::prepare_frame_path(file);
  auto frame = render::make_render_target(options);
  // Build it first so a zero sample count fails before any scene preparation.
  const auto pattern = render::stratified_pattern(options.samples_per_axis);
  auto prepared = render::prepare(*this);
  render::render_frame(prepared, resolved_camera(), frame, pattern);
  render::write_frame(file, frame);
}

std::size_t Scene::renderFrames(Animator &animator,
                                const std::filesystem::path &directory,
                                const RenderOptions &options) const {
  auto frame = render::make_render_target(options);
  const auto pattern = render::stratified_pattern(options.samples_per_axis);
  auto prepared = render::prepare(*this);
  return animator.for_each_frame(options.fps, [&](std::size_t index) {
    const auto file = directory / std::format("frame-{:06}.exr", index);
    render::prepare_frame_path(file);
    render::render_frame(prepared, resolved_camera(), frame, pattern);
    render::write_frame(file, frame);
  });
}
} // namespace smodel
