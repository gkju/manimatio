cmake_minimum_required(VERSION 3.29)
# -----------------------
# Project setup
# -----------------------
project(manimatio LANGUAGES C CXX)
find_package(OpenColorIO 2.5 CONFIG REQUIRED)
find_package(OpenImageIO CONFIG REQUIRED)
find_package(stduuid CONFIG REQUIRED)

option(ENABLE_LTO "ThinLTO over every C++ target and, when rustc shares clang's LLVM, the Rust crate" OFF)
if(ENABLE_LTO)
  include(CheckIPOSupported)
  check_ipo_supported()
  # Set before any target exists, so the cxxlib_* libraries, Catch2, the cxx bridge,
  # tests and snippets all compile to bitcode and meet in one LTO link.
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION ON)
endif()
set(ENABLE_CUDA_EXT "AUTO" CACHE STRING "Build the CUDA extension: AUTO, ON, or OFF")
set_property(CACHE ENABLE_CUDA_EXT PROPERTY TYPE STRING)
set_property(CACHE ENABLE_CUDA_EXT PROPERTY STRINGS AUTO ON OFF)
string(TOUPPER "${ENABLE_CUDA_EXT}" cuda_ext_mode)
if(NOT cuda_ext_mode MATCHES "^(AUTO|ON|OFF)$")
  message(FATAL_ERROR "ENABLE_CUDA_EXT must be AUTO, ON, or OFF")
endif()
# Needs nanobind, which neither vcpkg.json nor the flake provides yet.
option(ENABLE_PYBINDINGS "Build the nanobind Python module" OFF)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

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

if(ENABLE_LTO)
  # The linker must read rustc's bitcode, which is only safe from the same LLVM
  # major version. Otherwise the crate keeps the thin LTO of Cargo's release profile.
  string(REGEX MATCH "^[0-9]+" cxx_llvm_major "${CMAKE_CXX_COMPILER_VERSION}")
  if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang" AND cxx_llvm_major STREQUAL Rust_LLVM_VERSION_MAJOR)
    corrosion_add_target_local_rustflags(manimatio_rust_lib -Clinker-plugin-lto)
  else()
    message(WARNING "rustc uses LLVM ${Rust_LLVM_VERSION} and the C++ compiler is "
      "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}: Rust and C++ get separate LTO")
  endif()
endif()

# CXX bridge
corrosion_add_cxxbridge(rust_bridge
  CRATE manimatio_rust_lib
  REGEN_TARGET regen_manimatio_rust_lib_cxxbridge
  FILES lib.rs
)

# Typst package downloads use native-tls; Corrosion does not forward openssl-sys's link directives.
find_package(OpenSSL REQUIRED)
target_link_libraries(rust_bridge INTERFACE OpenSSL::SSL OpenSSL::Crypto)

# -----------------------
# Catch2 setup
# -----------------------
include(CTest)
if(BUILD_TESTING)
  FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.13.0
  )
  FetchContent_MakeAvailable(Catch2)
  list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
  include(Catch)
endif()

# -----------------------
# C++ module libraries, in dependency order
# -----------------------
add_custom_target(tests)
# Snippets are EXCLUDE_FROM_ALL; build them with --target snippets.
add_custom_target(snippets)
include(${CMAKE_SOURCE_DIR}/cmake/CxxLib.cmake)
foreach(lib IN ITEMS math gfx smodel render)
  add_subdirectory(src/cpp/cxxlibs/${lib} cxxlib_${lib})
endforeach()

if(ENABLE_PYBINDINGS)
  add_subdirectory(src/cpp/bindings/python)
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
endif()
# Graph inspection and authoring use the main C++ compiler and standard library.
add_subdirectory(src/cpp/cuda_ext/host)

