# Recipes use this preset; override it per call, e.g. `just preset=nix-release snippet render sdf`
preset := "nix-dev"
build_dir := "build/" + preset

# List all available commands
default:
    @just --list

# Build everything
build:
    cmake --build --preset {{preset}}

# Configure and build the cross-language ThinLTO release
release:
    cmake --preset nix-release-lto
    cmake --build --preset nix-release-lto

# Build and run all unit tests; JUnit and the log land in the build directory
[positional-arguments]
test *args:
    cmake --build --preset {{preset}} --target tests
    ctest --preset {{preset}} "$@"

# Build and run one library's tests; extra arguments are Catch2 filters (e.g. `just test-mod math "[tensor]"`)
[positional-arguments]
test-mod module *args:
    cmake --build --preset {{preset}} --target test_cxxlib_{{module}}
    shift; ./{{build_dir}}/tests/test_cxxlib_{{module}} "$@"

# Build all snippets
snippets:
    cmake --build --preset {{preset}} --target snippets

# Build and run a specific snippet (e.g., `just snippet render sdf`)
snippet module name:
    cmake --build --preset {{preset}} --target snippet_cxxlib_{{module}}_{{name}}
    ./{{build_dir}}/snippets/snippet_cxxlib_{{module}}_{{name}}

# Configure CUDA, then build and run the Expr dot product example
cuda-dot:
    cmake --preset {{preset}} -DENABLE_CUDA_EXT=ON
    cmake --build --preset {{preset}} --target run_cuda_dot

# Reconfigure the CMake project; extra arguments go to cmake
[positional-arguments]
reconfigure *args:
    cmake --preset {{preset}} "$@"

# Clean the build directory
clean:
    rm -rf {{build_dir}}

# Regenerate clangd's module maps without compiling; render's collation covers every library it links
modules-refresh:
    ninja -C {{build_dir}} build.ninja
    ninja -C {{build_dir}} cxxlib_render/CMakeFiles/cxxlib_render.dir/CXX.dd

# Build every library's modules, so clangd finds current BMIs
modules-build:
    cmake --build --preset {{preset}} --target cxxlib_render

watch-modules:
    watchexec --watch src/cpp/cxxlibs --exts ixx,hpp --debounce 500ms --restart -- just modules-build
