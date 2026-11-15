cmake_minimum_required(VERSION 3.28)
# NVCC already compiles host code in .cu files. A separate CXX language here can
# pick up the main project's compiler and mix its runtime with NVCC's.
project(cuda_ext_project LANGUAGES CUDA)

if(NOT DEFINED CMAKE_CUDA_STANDARD)
  set(CMAKE_CUDA_STANDARD 20)
  if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND
     CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.3)
    set(CMAKE_CUDA_STANDARD 23)
  endif()
endif()
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA" AND
   CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 13.3)
  # CMake 4.1 predates NVCC's C++23 support.
  if(NOT DEFINED CMAKE_CUDA23_STANDARD_COMPILE_OPTION)
    set(CMAKE_CUDA23_STANDARD_COMPILE_OPTION "-std=c++23")
    set(CMAKE_CUDA23_EXTENSION_COMPILE_OPTION "-std=c++23")
  endif()
endif()

# -B makes the system host compiler find its own linker inside the Nix shell.
if(UNIX AND IS_ABSOLUTE "${CMAKE_CUDA_HOST_LINK_LAUNCHER}")
  get_filename_component(cuda_host_compiler_dir "${CMAKE_CUDA_HOST_LINK_LAUNCHER}" DIRECTORY)
  add_link_options("-B${cuda_host_compiler_dir}")
endif()

# Embed the host C++ runtime on Linux. A system library search path can load
# the wrong libc into the process using this library (notably under Nix).
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Hide the embedded runtime's symbols so they cannot replace the app's STL.
  add_link_options(-static-libstdc++ -static-libgcc "LINKER:--exclude-libs,ALL")
endif()

# Only the C entry points are public; C++ objects and exceptions stay inside.
set(CMAKE_CUDA_VISIBILITY_PRESET hidden)
if(NOT WIN32)
  add_compile_options("$<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-Xcompiler=-fvisibility-inlines-hidden>")
endif()

add_library(cuda_ext SHARED cuda_ext.cu dot.cu)
target_include_directories(cuda_ext PUBLIC ${CMAKE_CURRENT_LIST_DIR}/include)
target_compile_definitions(cuda_ext PRIVATE CUDA_EXT_BUILD)

include(CTest)
if(BUILD_TESTING)
  include(${CMAKE_CURRENT_LIST_DIR}/../../cxxlibs/math/GraphHeaders.cmake)
  add_executable(test_graph_headers tests/test_graph_headers.cu)
  # Keep the shared headers usable with CUDA 12 even on a newer local toolkit.
  set_target_properties(test_graph_headers PROPERTIES CUDA_STANDARD 20)
  target_link_libraries(test_graph_headers PRIVATE math_graph_headers)
  add_test(NAME cuda_graph_headers COMMAND test_graph_headers)

  add_executable(test_dot tests/test_dot.cu)
  target_link_libraries(test_dot PRIVATE cuda_ext)
  add_test(NAME cuda_dot_kernel COMMAND test_dot)
  set_tests_properties(cuda_dot_kernel PROPERTIES SKIP_RETURN_CODE 77)
endif()
