find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(manimatio NOMINSIZE module.cpp)
target_link_libraries(manimatio PRIVATE cxxlib_render)
