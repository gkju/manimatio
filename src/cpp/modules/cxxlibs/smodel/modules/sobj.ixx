module;

#include <stduuid/uuid.h>

export module smodel:sobj;

import :util;

export namespace smodel {
class SObj {
  uuids::uuid id;

public:
  SObj() : id(generate_uuid()) {}
  SObj(const SObj &) = delete;
  SObj(SObj &&) = delete;
  SObj &operator=(const SObj &) = delete;
  SObj &operator=(SObj &&) = delete;
  virtual ~SObj() = 0;

  const uuids::uuid &get_id() const { return id; }
};

inline SObj::~SObj() = default;
}; // namespace smodel
