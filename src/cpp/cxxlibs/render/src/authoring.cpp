module;
#include <cstddef>
#include <filesystem>

// Scene's render members live here so only this unit of smodel imports render.
module smodel;
import render;

namespace smodel {
void Scene::render_still(const std::filesystem::path &file,
                         const RenderOptions &options) const {
  ::render::render_still(*this, file, options);
}

std::size_t Scene::render_frames(Animator &animator,
                                 const std::filesystem::path &directory,
                                 const RenderOptions &options) const {
  return ::render::render_frames(*this, animator, directory, options);
}
} // namespace smodel
