module;
#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <utility>

export module smodel:animation;
import math;
import :sobj;

export namespace smodel {
struct AnimationSpan {
  const math::Expr<double> T, t; // Absolute and local seconds, both held at the endpoints.
  const math::Expr<double> duration;
  const math::Expr<bool> before, active;

  AnimationSpan(const math::Expr<double> &clock, double start, const math::Expr<double> &end)
      : T(math::min(math::max(clock, start), end)), t(T - start), duration(end - start), before(clock < start),
        active(math::select(before, false, clock < end)) {}
};

struct AnimationClip : AnimationSpan {
  const math::Expr<double> progress;
  const math::Expr<bool> past_start = 0.0 < t;

  template <typename V>
  math::Expr<V> morph(const math::Expr<V> &old, const math::Expr<V> &from, const math::Expr<V> &to) const {
    const auto mixed = (1.0 - progress) * from + progress * to;
    const auto during = math::select(past_start, mixed, from);
    return math::select(before, old, math::select(active, during, to));
  }
};

using Animation = std::function<void(const AnimationClip &)>;

struct SceneOverlay {
  std::shared_ptr<SObj> object;
  math::Expr<bool> present;
};

class Sequence : public AnimationSpan {
  struct Timing;
  std::shared_ptr<Timing> timing_;
  math::Expr<double> clock_;
  Sequence(const math::Expr<double> &clock, std::shared_ptr<Timing> timing);
  Timing &open_timeline() const;

public:
  explicit Sequence(const math::Expr<double> &clock);
  double cursor() const;
  math::Expr<bool> before_cursor() const;
  Sequence subsequence();
  AnimationClip anim(const Animation &action, std::chrono::duration<double> duration = std::chrono::seconds{1});
  SceneOverlay overlay(std::shared_ptr<SObj> object) const;
  SceneOverlay overlay(std::shared_ptr<SObj> object, const AnimationSpan &span) const {
    return {std::move(object), span.active};
  }
};

class Animator {
  math::Param<double> clock_;

public:
  const math::Expr<double> t; // Unrestricted seconds, shared with the caller's time Param.
  Sequence timeline;
  std::chrono::duration<double> start{0};
  std::optional<std::chrono::duration<double>> duration;

  explicit Animator(math::Param<double> clock = {}) : clock_(std::move(clock)), t(clock_), timeline(t) {}
  Sequence subsequence() { return timeline.subsequence(); }
  void seek(double seconds);
  // Sample [start, start + duration), then restore the caller's playhead.
  std::size_t for_each_frame(double fps, const std::function<void(std::size_t)> &draw);
};
} // namespace smodel
