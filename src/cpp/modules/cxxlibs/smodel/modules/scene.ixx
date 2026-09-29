module;

#include <memory>
#include <optional>
#include <vector>

export module smodel:scene;
export import math;
import :sobj;

export namespace smodel {
class Scene {
public:
  std::vector<std::shared_ptr<SObj>> objects;
};

/*

this is deprecated now. let animator just be a param

The Animator simply holds a time series of values to which to set ParamNode
to as the scene progresses. For Tensors we can tabulate such animations directly
and for arbitrary types we can store type erased lambdas/std::fns

The renderer is concerned with resolution, output, propagating the animation
etc. The Scene and Animator should be thought of as DTOs, for convenient
layouting and adding objects they can be aware of the default viewport/renderer

^ note to self: adding a viewport DTO seems like a sensible idea but probably as
some optional helper st doing addTypst("abcdef") can easily be centered, sized,
etc (then the scene would read the default viewport/current viewport if
animated)
*/
class Animator {
  std::optional<Scene *> scene;
  math::Param<double> time;
};
}; // namespace smodel
