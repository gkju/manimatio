include_guard(GLOBAL)

# Shared with the NVCC project; using the graph headers does not import modules.
add_library(math_graph_headers INTERFACE)
target_include_directories(math_graph_headers INTERFACE "${CMAKE_CURRENT_LIST_DIR}/include")
target_compile_features(math_graph_headers INTERFACE cxx_std_20)
