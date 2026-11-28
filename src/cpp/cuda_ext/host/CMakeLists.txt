if(TARGET cuda_ext_host)
  # The sample reads Expr nodes with the app's C++ compiler, then calls the C API
  # built by NVCC. Graph objects stay on this side of that boundary.
  add_executable(snippet_cuda_ext_host_dot EXCLUDE_FROM_ALL snippets/dot.cpp)
  target_link_libraries(snippet_cuda_ext_host_dot PRIVATE cuda_ext_host cxxlib_math)
  set_target_properties(snippet_cuda_ext_host_dot PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/snippets)
  add_dependencies(snippets snippet_cuda_ext_host_dot)
  copy_cuda_runtime(snippet_cuda_ext_host_dot)
  add_custom_target(run_cuda_dot
    COMMAND $<TARGET_FILE:snippet_cuda_ext_host_dot>
    DEPENDS snippet_cuda_ext_host_dot
    USES_TERMINAL
    VERBATIM)
  if(WIN32)
    add_custom_command(TARGET snippet_cuda_ext_host_dot POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        $<TARGET_RUNTIME_DLLS:snippet_cuda_ext_host_dot>
        $<TARGET_FILE_DIR:snippet_cuda_ext_host_dot>
      COMMAND_EXPAND_LISTS)
  endif()
  if(BUILD_TESTING)
    add_test(NAME cuda_dot_interop COMMAND snippet_cuda_ext_host_dot)
    set_tests_properties(cuda_dot_interop PROPERTIES SKIP_RETURN_CODE 77)
    add_dependencies(tests snippet_cuda_ext_host_dot)
  endif()
endif()
