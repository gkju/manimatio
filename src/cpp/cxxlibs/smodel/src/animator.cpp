module;
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

module smodel;

namespace smodel {
struct Sequence::Timing {
  double start;
  math::Param<double> end{start}; // Clock expressions follow the end as clips are appended.
  std::shared_ptr<Timing> parent;
  std::weak_ptr<Timing> open_child;
  std::optional<AnimationSpan> last_clip;
  bool sealed = false;
  bool authoring_clip = false;

  void require_idle() const {
    if (authoring_clip)
      throw std::logic_error("Apply simultaneous actions to the current clip");
  }

  void seal_child() {
    if (auto child = open_child.lock())
      child->sealed = true;
    open_child.reset();
  }
};

Sequence::Sequence(const math::Expr<double> &clock, std::shared_ptr<Timing> timing)
    : AnimationSpan(clock, timing->start, timing->end), timing_(std::move(timing)), clock_(clock) {}

Sequence::Sequence(const math::Expr<double> &clock) : Sequence(clock, std::make_shared<Timing>(0.0)) {}

double Sequence::cursor() const { return timing_->end.get(); }

Sequence::Timing &Sequence::open_timeline() const {
  for (auto *span = timing_.get();; span = span->parent.get()) {
    if (span->sealed)
      throw std::logic_error("A later sibling has already fixed this sequence's end");
    if (!span->parent)
      return *span;
  }
}

math::Expr<bool> Sequence::before_cursor() const {
  open_timeline();
  return clock_ < cursor();
}

Sequence Sequence::subsequence() {
  open_timeline().require_idle();
  auto child = std::make_shared<Timing>(cursor());
  child->parent = timing_;
  timing_->seal_child();
  timing_->open_child = child;
  return Sequence(clock_, std::move(child));
}

AnimationClip Sequence::anim(const Animation &action, std::chrono::duration<double> duration) {
  auto &timeline = open_timeline();
  timeline.require_idle();
  const double start = cursor(), end = start + duration.count();
  if (!std::isfinite(end) || !(end > start))
    throw std::invalid_argument("An animation needs a finite, positive duration");
  AnimationSpan span{clock_, start, end};
  AnimationClip clip{span, span.t / span.duration};
  timeline.authoring_clip = true;
  try {
    action(clip);
  } catch (...) {
    timeline.authoring_clip = false;
    throw;
  }
  timeline.authoring_clip = false;
  timing_->seal_child();
  for (auto timing = timing_; timing; timing = timing->parent) {
    timing->end.set(end);
    timing->last_clip.emplace(span);
  }
  return clip;
}

SceneOverlay Sequence::overlay(std::shared_ptr<SObj> object) const {
  if (!timing_->last_clip)
    throw std::logic_error("An overlay needs an animation span");
  return overlay(std::move(object), *timing_->last_clip);
}

void Animator::seek(double seconds) {
  if (!std::isfinite(seconds))
    throw std::invalid_argument("Animation time must be finite");
  clock_.set(seconds);
}

std::size_t Animator::for_each_frame(double fps,
                                     const std::function<void(std::size_t)> &draw) {
  const double first = start.count(), end = timeline.cursor();
  const double length = duration ? duration->count() : (end > 0 ? std::max(0.0, end - first) : 1.0);
  if (!(std::isfinite(fps) && fps > 0 && std::isfinite(first) && length >= 0 &&
        std::isfinite(first + length)))
    throw std::invalid_argument("Invalid animation interval or frame rate");
  if (length * fps >=
      static_cast<double>(std::numeric_limits<std::size_t>::max()))
    throw std::length_error("Too many animation frames");
  if (length == 0)
    return 0;

  // A tracked clock has both a source expression and a stored time. Untrack
  // it to save the stored time, then restore both after rendering.
  const auto previous_source = clock_.tracked_expression();
  clock_.untrack();
  const double previous_time = clock_.get();
  const auto restore = [&] {
    clock_.set(previous_time);
    if (previous_source)
      clock_.track(*previous_source);
  };
  std::size_t index = 0;
  try {
    for (; static_cast<double>(index) / fps < length; ++index) {
      clock_.set(first + static_cast<double>(index) / fps);
      draw(index);
    }
  } catch (...) {
    restore();
    throw;
  }
  restore();
  return index;
}
} // namespace smodel
