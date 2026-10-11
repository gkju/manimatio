{
  description = "Manimatio flake";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" "x86_64-darwin" "aarch64-darwin" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system);
    in {
      devShells = forAllSystems (system:
        let 
          pkgs = import nixpkgs { inherit system; };
          stdenv = pkgs.llvmPackages.libcxxStdenv;
          clangTools = pkgs.clang-tools.override { enableLibcxx = true; };

	        clangScanDepsWrapper = pkgs.writeShellScriptBin "clang-scan-deps" ''
            # Dynamically extract the hidden includes at RUNTIME so Ninja can't strip them
            INCLUDES=$(clang++ -E -x c++ - -v 2>&1 </dev/null | awk '/#include <...>/ {flag=1; next} /End of search/ {flag=0} flag {printf "-isystem %s ", $1}')
            
            # Forward everything to the real scanner
            exec ${clangTools}/bin/clang-scan-deps "$@" $INCLUDES
          '';

          # Base packages
          commonPackages = with pkgs; [
            cmake ninja
            stdenv.cc lld llvm clangTools
            clangScanDepsWrapper
            rustc cargo
            git pkg-config
            python3
            just
            autoconf automake libtool autoconf-archive m4 
            gperf flex bison gettext
            openssl
            watchexec
          ];

          # Linux-only packages
          linuxPackages = with pkgs; lib.optionals stdenv.isLinux [
            mold
            util-linux
            mesa libGL
            xorg.libX11 xorg.libXcursor xorg.libXinerama xorg.libXi
          ];

          # macOS-only packages
	        darwinPackages = with pkgs; lib.optionals stdenv.isDarwin [
            apple-sdk
          ];
        in {
          default = pkgs.mkShell.override { inherit stdenv; } {
            packages = commonPackages ++ linuxPackages ++ darwinPackages;

            shellHook = ''
              export VCPKG_ROOT="$PWD/vcpkg"
              export VCPKG_DOWNLOADS="$PWD/.vcpkg/downloads"
              export VCPKG_DEFAULT_BINARY_CACHE="$PWD/.vcpkg/bincache"
              export PATH=$VCPKG_ROOT:$PATH
              export WRAPPED_CLANG_SCAN_DEPS="${clangScanDepsWrapper}/bin/clang-scan-deps"
              
              export VCPKG_FORCE_SYSTEM_BINARIES=1
              
              mkdir -p "$VCPKG_DOWNLOADS" "$VCPKG_DEFAULT_BINARY_CACHE"
              
              # Keep the Rust CXX bridge on the same C++ ABI as the compiler.
              export CXXSTDLIB="c++"

              # NVCC uses the system toolkit and host compiler in its sub-build.
              if ! command -v nvcc >/dev/null 2>&1 && [ -x /usr/local/cuda/bin/nvcc ]; then
                export PATH="/usr/local/cuda/bin:$PATH"
              fi
              if [ -x /usr/bin/g++ ]; then
                export CUDAHOSTCXX="''${CUDAHOSTCXX:-/usr/bin/g++}"
              fi

              # Nix's loader does not read the host's driver library cache.
              cuda_driver_dir=/run/opengl-driver/lib
              if [ ! -e "$cuda_driver_dir/libcuda.so.1" ]; then
                # WSL's CUDA driver also loads DXCore from its driver directory.
                case "$(uname -r)" in
                  *[Mm]icrosoft*) cuda_driver_dir=/usr/lib/wsl/lib ;;
                esac
              fi
              if [ ! -e "$cuda_driver_dir/libcuda.so.1" ] && [ -x /sbin/ldconfig ]; then
                cuda_driver_dir="$PWD/.direnv/cuda-driver"
                mkdir -p "$cuda_driver_dir"
                case "$(uname -m)" in
                  x86_64) cuda_host_arch_tag=x86-64 ;;
                  aarch64) cuda_host_arch_tag=AArch64 ;;
                  *) cuda_host_arch_tag=unsupported ;;
                esac
                # Expose only native NVIDIA libraries, never the host libc/libstdc++.
                /sbin/ldconfig -p | awk -v arch="$cuda_host_arch_tag" '
                  $1 ~ /^lib(cuda[.]so|nvidia-)/ && index($0, arch) { print $1, $NF }
                ' | while read -r cuda_soname cuda_library; do
                  ln -sfn "$cuda_library" "$cuda_driver_dir/$cuda_soname"
                done
              fi
              if [ -e "$cuda_driver_dir/libcuda.so.1" ]; then
                export LD_LIBRARY_PATH="$cuda_driver_dir''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
              fi

              if [ ! -f "$VCPKG_ROOT/bootstrap-vcpkg.sh" ]; then
                echo "ERROR: $VCPKG_ROOT/bootstrap-vcpkg.sh not found."
                echo "Did you forget to checkout the vcpkg submodule?"
                exit 1
              fi


              if [ ! -f "$VCPKG_ROOT/vcpkg" ]; then
                echo "Bootstrapping vcpkg submodule..."
                chmod +x "$VCPKG_ROOT/bootstrap-vcpkg.sh"
                "$VCPKG_ROOT/bootstrap-vcpkg.sh" -disableMetrics
              fi

              mkdir -p .direnv
              ln -sf "${clangTools}/bin/clangd" .direnv/clangd

              PRESET_BUILD_DIR="build/nix-dev"

              echo "Dev shell ready. Use 'just reconfigure' to start the build."
            '';
          };
        });
    };
}
