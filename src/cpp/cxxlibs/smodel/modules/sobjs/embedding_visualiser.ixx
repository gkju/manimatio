module;
#include <functional>
#include <type_traits>
#include <utility>
#include <vector>

export module smodel:sobj.embedding_visualiser;
import math;
import :embedding;
import :render_desc;
import :sobj;
import :spatial;
import :transformable;

export namespace smodel {
class EmbeddingVisualiser final : public CapSet<EmbeddingVisualiser, Transform, RenderDescription>,
                                  public Transformable {
  std::function<std::vector<PlacedSurfaceDesc>()> surfaces_;

public:
  // Resolve positions at scene preparation, after the author has finished editing the vector.
  template <typename T, typename Marker>
    requires std::is_invocable_r_v<SurfaceDesc, const Marker &, const T &>
  EmbeddingVisualiser(EmbeddingSet<T> groups, Marker marker)
      : surfaces_([groups = std::move(groups), marker = std::move(marker)] {
          const auto positions = groups.placed_positions();
          const auto &root = groups.root();
          std::vector<PlacedSurfaceDesc> surfaces;
          surfaces.reserve(root.size());
          for (std::size_t i = 0; i < root.size(); ++i)
            surfaces.push_back({root.element_id(i), Transform::translation(positions[i]), marker(root[i])});
          return surfaces;
        }) {}

  template <typename T>
  explicit EmbeddingVisualiser(EmbeddingSet<T> groups, math::Expr<double> radius = 0.1)
      : EmbeddingVisualiser(std::move(groups),
                            [radius](const T &) { return SurfaceDesc{DiskDesc{radius}, {Diffuse{}}}; }) {}

  using Transformable::capability;
  RenderDescription capability(std::type_identity<RenderDescription>) const { return surfaces_(); }
};
} // namespace smodel
