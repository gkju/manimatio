include(ExternalProject)

# Build kernels with NVCC separately, then link the resulting library into the
# app. This keeps NVCC's host compiler separate from the main C++ toolchain.
set(CUDA_EXT_SRC_DIR ${CMAKE_CURRENT_LIST_DIR}/../project)
set(CUDA_EXT_BIN_DIR ${CMAKE_BINARY_DIR}/cuda_ext-build)
get_property(cuda_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)

set(cuda_configure_args
  -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
  -DBUILD_TESTING=${BUILD_TESTING}
  "-DCMAKE_CUDA_COMPILER=${CUDAToolkit_NVCC_EXECUTABLE}"
)
set(cuda_forward_settings CMAKE_CUDA_HOST_COMPILER CMAKE_CUDA_ARCHITECTURES)
if(cuda_multi_config)
  list(APPEND cuda_forward_settings CMAKE_CONFIGURATION_TYPES)
endif()
foreach(setting IN LISTS cuda_forward_settings)
  if(DEFINED ${setting})
    # Keep lists such as "120;121" in one -D argument. LIST_SEPARATOR restores
    # their semicolons when ExternalProject invokes CMake.
    string(REPLACE ";" "|" cuda_setting_value "${${setting}}")
    list(APPEND cuda_configure_args "-D${setting}=${cuda_setting_value}")
  endif()
endforeach()

set(cuda_library_dir "${CUDA_EXT_BIN_DIR}")
if(cuda_multi_config)
  string(APPEND cuda_library_dir "/$<CONFIG>")
endif()
set(cuda_build_byproducts
  "${cuda_library_dir}/${CMAKE_SHARED_LIBRARY_PREFIX}cuda_ext${CMAKE_SHARED_LIBRARY_SUFFIX}")
if(WIN32)
  # Windows links against the import library and loads the DLL at runtime.
  list(APPEND cuda_build_byproducts
    "${cuda_library_dir}/${CMAKE_IMPORT_LIBRARY_PREFIX}cuda_ext${CMAKE_IMPORT_LIBRARY_SUFFIX}")
endif()
ExternalProject_Add(cuda_ext_build
  SOURCE_DIR ${CUDA_EXT_SRC_DIR}
  BINARY_DIR ${CUDA_EXT_BIN_DIR}
  LIST_SEPARATOR "|"
  CMAKE_ARGS ${cuda_configure_args}
  BUILD_BYPRODUCTS ${cuda_build_byproducts}
  # Let the sub-build check for source edits each time; it rebuilds only changes.
  BUILD_ALWAYS TRUE
  INSTALL_COMMAND ""
)

# Expose the sub-build's library and C header as a normal link target for the app.
add_library(cuda_ext_host SHARED IMPORTED GLOBAL)
add_dependencies(cuda_ext_host cuda_ext_build)
set_target_properties(cuda_ext_host PROPERTIES
  IMPORTED_LOCATION "${CUDA_EXT_BIN_DIR}/${CMAKE_SHARED_LIBRARY_PREFIX}cuda_ext${CMAKE_SHARED_LIBRARY_SUFFIX}")
if(WIN32)
  set_target_properties(cuda_ext_host PROPERTIES
    IMPORTED_IMPLIB "${CUDA_EXT_BIN_DIR}/${CMAKE_IMPORT_LIBRARY_PREFIX}cuda_ext${CMAKE_IMPORT_LIBRARY_SUFFIX}")
endif()
if(cuda_multi_config)
  set_property(TARGET cuda_ext_host PROPERTY IMPORTED_CONFIGURATIONS ${CMAKE_CONFIGURATION_TYPES})
  foreach(config IN LISTS CMAKE_CONFIGURATION_TYPES)
    string(TOUPPER "${config}" config_upper)
    set_target_properties(cuda_ext_host PROPERTIES
      IMPORTED_LOCATION_${config_upper} "${CUDA_EXT_BIN_DIR}/${config}/${CMAKE_SHARED_LIBRARY_PREFIX}cuda_ext${CMAKE_SHARED_LIBRARY_SUFFIX}")
    if(WIN32)
      set_target_properties(cuda_ext_host PROPERTIES
        IMPORTED_IMPLIB_${config_upper} "${CUDA_EXT_BIN_DIR}/${config}/${CMAKE_IMPORT_LIBRARY_PREFIX}cuda_ext${CMAKE_IMPORT_LIBRARY_SUFFIX}")
    endif()
  endforeach()
endif()
target_include_directories(cuda_ext_host INTERFACE ${CUDA_EXT_SRC_DIR}/include)

# An unchanged import library may leave the executable up to date while its DLL
# changes. Copy on each requested build, including builds that skip linking.
function(copy_cuda_runtime target)
  if(WIN32)
    add_custom_target(${target}_cuda_runtime
      COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${target}>"
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "$<TARGET_FILE:cuda_ext_host>" "$<TARGET_FILE_DIR:${target}>"
      DEPENDS cuda_ext_build
      VERBATIM)
    add_dependencies(${target} ${target}_cuda_runtime)
  endif()
endfunction()

# Check the shared node headers in NVCC's host runtime.
if(BUILD_TESTING)
  # The sub-build compiles these test executables.
  add_dependencies(tests cuda_ext_build)
  add_test(NAME cuda_graph_headers
    COMMAND "${cuda_library_dir}/test_graph_headers${CMAKE_EXECUTABLE_SUFFIX}")
  add_test(NAME cuda_dot_kernel
    COMMAND "${cuda_library_dir}/test_dot${CMAKE_EXECUTABLE_SUFFIX}")
  set_tests_properties(cuda_dot_kernel PROPERTIES SKIP_RETURN_CODE 77)
endif()
