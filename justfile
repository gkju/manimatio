# Set the default preset used for local dev
preset := "nix-dev"
build_dir := "build/" + preset

# List all available commands
default:
    @just --list

# Build everything
build:
    cmake --build --preset {{preset}}

release:
    cmake --build --preset nix-release-lto

# Build and run all unit tests
test *args:
    cmake --build --preset {{preset}} --target tests
    ctest --test-dir {{build_dir}} --output-on-failure {{args}}
    
test-ci *args:
    cmake --build --preset {{preset}} --target tests
    mkdir -p {{build_dir}}/test-results
    ctest --preset {{preset}} {{args}}
# Build and run a specific module's test (e.g., `just test-mod math`)
test-mod module:
    cmake --build --preset {{preset}} --target test_cxxlib_{{module}}
    ctest --test-dir {{build_dir}} -R "test_cxxlib_{{module}}" --output-on-failure

# Build all snippets
snippets:
    cmake --build --preset {{preset}} --target snippets

# Build and run a specific snippet (e.g., `just snippet math test`)
snippet module name:
    cmake --build --preset {{preset}} --target snippet_cxxlib_{{module}}_{{name}}
    ./{{build_dir}}/snippets/snippet_cxxlib_{{module}}_{{name}}

# Configure CUDA, then build and run the Expr dot product example
cuda-dot:
    cmake --preset {{preset}} -DENABLE_CUDA_EXT=ON
    cmake --build --preset {{preset}} --target run_cuda_dot

# Reconfigure the CMake project
reconfigure:
    cmake --preset {{preset}}

# Clean the build directory
clean:
    rm -rf {{build_dir}}

modules-refresh:
      ninja -C {{build_dir}} build.ninja
      ninja -C {{build_dir}} CMakeFiles/cxxlibs.dir/CXX.dd

modules-build:
    cmake --build --preset {{preset}} --target cxxlibs

watch-modules:
    watchexec --watch src/cpp/modules/cxxlibs --exts ixx,cppm,mpp,h,hpp --debounce 500ms --restart -- just modules-build
