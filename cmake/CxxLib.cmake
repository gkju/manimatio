# add_cxxlib(<name> DEPS <targets>...) defines cxxlib_<name> from the calling
# directory: modules/**/*.ixx are its module interfaces and src/**/*.cpp its other
# units. tests/ becomes test_cxxlib_<name> and each snippets/<stem>.cpp becomes
# snippet_cxxlib_<name>_<stem>; both link only this library and what it links.
function(add_cxxlib name)
  cmake_parse_arguments(PARSE_ARGV 1 arg "" "" DEPS)
  set(lib cxxlib_${name})
  set(dir ${CMAKE_CURRENT_SOURCE_DIR})

  file(GLOB_RECURSE interfaces CONFIGURE_DEPENDS ${dir}/modules/*.ixx)
  file(GLOB_RECURSE sources CONFIGURE_DEPENDS ${dir}/src/*.cpp)
  add_library(${lib} STATIC ${sources})
  target_sources(${lib} PUBLIC FILE_SET CXX_MODULES FILES ${interfaces})
  target_link_libraries(${lib} PUBLIC ${arg_DEPS})

  file(GLOB_RECURSE snippets CONFIGURE_DEPENDS ${dir}/snippets/*.cpp)
  foreach(src IN LISTS snippets)
    cmake_path(GET src STEM stem)
    set(snippet snippet_${lib}_${stem})
    add_executable(${snippet} EXCLUDE_FROM_ALL ${src})
    target_link_libraries(${snippet} PRIVATE ${lib})
    set_target_properties(${snippet} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/snippets)
    add_dependencies(snippets ${snippet})
  endforeach()

  file(GLOB_RECURSE tests CONFIGURE_DEPENDS ${dir}/tests/*.cpp)
  if(BUILD_TESTING AND tests)
    add_executable(test_${lib} ${tests})
    target_link_libraries(test_${lib} PRIVATE ${lib} Catch2::Catch2WithMain)
    set_target_properties(test_${lib} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/tests)
    catch_discover_tests(test_${lib})
    add_dependencies(tests test_${lib})
  endif()
endfunction()
