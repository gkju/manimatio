cmake_minimum_required(VERSION 3.28)
if(DEFINED ENV{WRAPPED_CLANG_SCAN_DEPS})
    set(CMAKE_CXX_COMPILER_CLANG_SCAN_DEPS "$ENV{WRAPPED_CLANG_SCAN_DEPS}" CACHE FILEPATH "Force Nix wrapper" FORCE)
endif()
# -----------------------
# Project setup
# -----------------------
project(manimatio LANGUAGES C CXX)
find_package(OpenColorIO 2.5 CONFIG REQUIRED)
find_package(OpenImageIO CONFIG REQUIRED)
find_package(stduuid CONFIG REQUIRED)

option(ENABLE_LTO "Enable cross-language link-time optimization (LTO)" OFF)
set(ENABLE_CUDA_EXT "AUTO" CACHE STRING "Build the CUDA extension: AUTO, ON, or OFF")
set_property(CACHE ENABLE_CUDA_EXT PROPERTY TYPE STRING)
set_property(CACHE ENABLE_CUDA_EXT PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${ENABLE_CUDA_EXT}" cuda_ext_mode)
if(NOT cuda_ext_mode MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "ENABLE_CUDA_EXT must be AUTO, ON, or OFF")
endif()
option(ENABLE_PYBINDINGS "Enable nanobind bindings" OFF)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# -----------------------
# Linker setup
# -----------------------
if(NOT WIN32)
  find_program(MOLD_PATH mold)
  if(MOLD_PATH)
      add_link_options("-fuse-ld=mold")
  else()
      find_program(LLD_PATH ld.lld)
      if(LLD_PATH)
          add_link_options("-fuse-ld=lld")
      endif()
  endif()
endif()

# -----------------------
# Rust sources
# -----------------------
include(FetchContent)

FetchContent_Declare(
    Corrosion
    GIT_REPOSITORY https://github.com/corrosion-rs/corrosion.git
    GIT_TAG v0.6.1
)
FetchContent_MakeAvailable(Corrosion)

corrosion_import_crate(MANIFEST_PATH ${CMAKE_SOURCE_DIR}/src/rust/Cargo.toml)

# CXX bridge
corrosion_add_cxxbridge(rust_bridge
  CRATE manimatio_rust_lib
  REGEN_TARGET regen_manimatio_rust_lib_cxxbridge
  FILES lib.rs
)

find_package(OpenSSL REQUIRED)
target_link_libraries(rust_bridge INTERFACE OpenSSL::SSL OpenSSL::Crypto)

# -----------------------
# Catch2 setup
# -----------------------
include(CTest)
if(BUILD_TESTING)
  include(${CMAKE_SOURCE_DIR}/cmake/SetupCatch.cmake)
  setup_catch()
endif()

# -----------------------
# C++ sources
# -----------------------
add_library(core STATIC
  src/cpp/core.cpp
)
target_link_libraries(core PUBLIC rust_bridge)

add_executable(app src/cpp/main.cpp)
target_link_libraries(app PRIVATE 
  core
)

# -----------------------
# CXX modules
# -----------------------
include(${CMAKE_SOURCE_DIR}/cmake/LoadCxxLibs.cmake)
load_cxxlibs("${CMAKE_SOURCE_DIR}/src/cpp/cxxlibs")

get_property(_cxxlibs GLOBAL PROPERTY AUTO_CXXLIB_TARGETS)
if(_cxxlibs)
  target_link_libraries(app PRIVATE ${_cxxlibs})
  target_compile_definitions(app PRIVATE HAS_CXXLIBS=1)
endif()

# -----------------------
# Optional CUDA nvcc library (separate sub-build)
# -----------------------
if(NOT cuda_ext_mode STREQUAL "OFF" AND NOT APPLE)
  # Discover NVCC without changing the main project's C++ compiler or STL.
  block(SCOPE_FOR VARIABLES PROPAGATE CUDAToolkit_FOUND CUDAToolkit_VERSION)
    # PATH locates executables, not CUDA libraries. Searching it for each
    # optional library is particularly slow with Windows mounts in WSL's PATH.
    cmake_path(CONVERT "$ENV{PATH}" TO_CMAKE_PATH_LIST cuda_program_paths)
    list(APPEND CMAKE_PROGRAM_PATH ${cuda_program_paths})
    set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH OFF)
    find_package(CUDAToolkit 12 QUIET)
  endblock()
endif()
if(cuda_ext_mode STREQUAL "OFF")
  message(STATUS "CUDA extension disabled (ENABLE_CUDA_EXT=OFF)")
elseif(APPLE OR NOT CUDAToolkit_FOUND OR NOT CUDAToolkit_NVCC_EXECUTABLE)
  if(cuda_ext_mode STREQUAL "ON")
    message(FATAL_ERROR
      "CUDA requires toolkit 12 or newer with NVCC on Linux or Windows. "
      "Set CUDAToolkit_ROOT or CUDACXX to select an installed toolkit, "
      "or use ENABLE_CUDA_EXT=AUTO to build without CUDA when unavailable.")
  endif()
  message(STATUS "CUDA extension unavailable; building without CUDA")
else()
  message(STATUS "CUDA extension enabled (NVCC ${CUDAToolkit_VERSION})")
  add_subdirectory(src/cpp/cuda_ext/host_link)
  target_link_libraries(app PRIVATE cuda_ext_host)
  copy_cuda_runtime(app)
  target_compile_definitions(app PRIVATE ENABLE_CUDA_EXT=1)
  if(WIN32)
    add_custom_command(TARGET app POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_RUNTIME_DLLS:app> $<TARGET_FILE_DIR:app>
      COMMAND_EXPAND_LISTS)
  endif()
endif()
# Graph inspection and authoring use the main C++ compiler and standard library.
add_subdirectory(src/cpp/cuda_ext/host)

# -----------------------
# Optional nanobind Python extension
# -----------------------
if(ENABLE_PYBINDINGS)
  add_subdirectory(src/cpp/bindings/python)
endif()

# -----------------------
# Cross-language LTO for release
# -----------------------
if(ENABLE_LTO)
  include(${CMAKE_SOURCE_DIR}/cmake/EnableCrossLangLTO.cmake)

  get_property(_snippets GLOBAL PROPERTY ALL_SNIPPET_TARGETS)
  get_property(_tests GLOBAL PROPERTY ALL_TEST_TARGETS)

  enable_cross_language_lto(TARGETS core app ${_snippets} ${_tests} RUST_TARGET manimatio_rust_lib)
endif()

# -----------------------
# Snippet runner (build with: cmake --build <preset> --target snippets)
# -----------------------
get_property(_snippets GLOBAL PROPERTY ALL_SNIPPET_TARGETS)
if(_snippets)
  add_custom_target(snippets DEPENDS ${_snippets})
endif()

get_property(_tests GLOBAL PROPERTY ALL_TEST_TARGETS)
if(_tests)
  add_custom_target(tests DEPENDS ${_tests})
  if(TARGET cuda_ext_build)
    add_dependencies(tests cuda_ext_build)
  endif()
endif()
