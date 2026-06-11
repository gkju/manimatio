module;

#include <vector>

export module smodel:scene;

import :sobj;

export namespace smodel {
class Scene {
  std::vector<SObj> objects;
};

class Animator {};
}; // namespace smodel