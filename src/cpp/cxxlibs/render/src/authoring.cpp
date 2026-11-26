module;
#include <cstddef>
#include <filesystem>
#include <format>

// Scene declares these methods. Their definitions use the renderer and image
// writers.
module smodel;
import render;

namespace smodel {
void Scene::renderFrame(const std::filesystem::path &file,
                        const RenderOptions &options) const {
  render::prepare_frame_path(file);
  auto frame = render::make_render_target(options);
  auto prepared = render::prepare(*this);
  render::render_frame(prepared, resolved_camera(), frame, {},
                       options.samples_per_axis);
  render::write_frame(file, frame);
}

std::size_t Scene::renderFrames(Animator &animator,
                                const std::filesystem::path &directory,
                                const RenderOptions &options) const {
  auto frame = render::make_render_target(options);
  auto prepared = render::prepare(*this);
  return animator.for_each_frame(options.fps, [&](std::size_t index) {
    const auto file = directory / std::format("frame-{:06}.exr", index);
    render::prepare_frame_path(file);
    render::render_frame(prepared, resolved_camera(), frame, {},
                         options.samples_per_axis);
    render::write_frame(file, frame);
  });
}
} // namespace smodel
