{
  description = "Locked Linux native and KVM guest dependencies for wgpu-external-frame CI and development";

  inputs = {
    # Pin stable NixOS (glibc 2.42) rather than rolling nixos-unstable (glibc 2.43+):
    # glibc 2.43+ versions standard libm symbols (acosf/asinf/atan2f/cosh/sinh) that
    # rustup's host-glibc rustc cannot dlopen when loading proc-macro .so crates on Ubuntu 24.04.
    nixpkgs.url = "https://channels.nixos.org/nixos-26.05/nixexprs.tar.xz";
  };

  outputs = { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" "aarch64-linux" ];
      forAllSystems = f: nixpkgs.lib.genAttrs systems (system: f system);
    in
    {
      packages = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
          kernel = pkgs.linuxPackages.kernel;
          kver = kernel.modDirVersion;
          emptyFirmware = pkgs.runCommand "wgpu-external-frame-empty-fw" { } "mkdir -p $out";
          guestModules = pkgs.makeModulesClosure {
            rootModules = [
              "virtio_pci"
              "9p"
              "9pnet_virtio"
              "vkms"
            ];
            kernel = kernel.modules;
            firmware = emptyFirmware;
            allowMissing = false;
          };
        in
        {
          guest-kernel = kernel;

          # Minimal initramfs for booting the Nix kernel inside QEMU/KVM over
          # virtio-9p mounts of host `/nix/store` (ro) and the workspace (rw).
          # Decompresses the small module closure during build so static busybox
          # `modprobe` needs no runtime decompression libraries.
          guest-initrd = pkgs.runCommand "wgpu-external-frame-guest-initrd"
            {
              nativeBuildInputs = [
                pkgs.cpio
                pkgs.gzip
                pkgs.kmod
                pkgs.xz
              ];
            }
            ''
              root="$(mktemp -d)"
              mkdir -p \
                "$root/bin" \
                "$root/dev" \
                "$root/etc" \
                "$root/lib/modules/${kver}" \
                "$root/nix/store" \
                "$root/proc" \
                "$root/run" \
                "$root/sys" \
                "$root/tmp" \
                "$root/work"

              cp "${pkgs.pkgsStatic.busybox}/bin/busybox" "$root/bin/busybox"
              chmod 0755 "$root/bin/busybox"
              for app in sh mount mkdir modprobe poweroff test sync cat ls sleep env chmod rm cp mv uname dirname basename mktemp tr grep sed head tail wc id which true false; do
                ln -s busybox "$root/bin/$app"
              done
              printf 'root:x:0:0:root:/tmp:/bin/sh\n' > "$root/etc/passwd"
              printf 'root:x:0:\n' > "$root/etc/group"

              cp -a "${guestModules}/lib/modules/${kver}/." "$root/lib/modules/${kver}/"
              chmod -R u+w "$root/lib/modules/${kver}"
              find "$root/lib/modules/${kver}" -name '*.ko.xz' -exec xz -d {} +
              depmod -b "$root" "${kver}"

              cat > "$root/init" <<'INIT'
              #!/bin/sh
              set -eu
              export PATH=/bin
              mount -t proc proc /proc
              mount -t sysfs sysfs /sys
              mount -t devtmpfs devtmpfs /dev
              mkdir -p /dev/shm /dev/pts
              mount -t tmpfs tmpfs /dev/shm
              mount -t tmpfs tmpfs /tmp
              mount -t tmpfs tmpfs /run

              modprobe virtio_pci
              modprobe 9pnet_virtio
              modprobe 9p
              test -c /dev/udmabuf || modprobe udmabuf
              modprobe vkms

              mount -t 9p -o trans=virtio,version=9p2000.L,ro,msize=262144 nixstore /nix/store
              mount -t 9p -o trans=virtio,version=9p2000.L,rw,msize=262144 work /work

              set +e
              /bin/sh /work/target/guest-run.sh
              rc=$?
              echo "$rc" > /work/target/guest-exit-code
              sync
              poweroff -f
              INIT
              chmod 0755 "$root/init"

              (cd "$root" && find . -print0 | cpio --null -ov --format=newc 2>/dev/null | gzip -1 > "$out")
            '';
        }
      );

      devShells = forAllSystems (system:
        let
          pkgs = import nixpkgs { inherit system; };
          inherit (pkgs) lib;

          rpathFlags = pkgsList:
            lib.concatMapStringsSep " " (p: "-rpath ${lib.getLib p}/lib") pkgsList;

          linuxLibs = [
            pkgs.libgbm
            pkgs.mesa
            pkgs.libglvnd
            pkgs.libdrm
            pkgs.wayland
            pkgs.libxkbcommon
            pkgs.libxcb
          ];

          linuxRpathLibs = [
            pkgs.libgbm
            pkgs.mesa
            pkgs.libglvnd
            pkgs.libdrm
            pkgs.wayland
            pkgs.libxkbcommon
            pkgs.libxcb
          ];

          gpuLibs = [
            pkgs.vulkan-loader
            pkgs.vulkan-headers
            pkgs.mesa
            pkgs.libglvnd
            pkgs.libgbm
            pkgs.libdrm
          ];

          gpuRpathLibs = [
            pkgs.vulkan-loader
            pkgs.mesa
            pkgs.libglvnd
            pkgs.libgbm
            pkgs.libdrm
          ];

          icdArch = if pkgs.stdenv.hostPlatform.isx86_64 then "x86_64" else "aarch64";
          kernelImage = if pkgs.stdenv.hostPlatform.isx86_64 then "bzImage" else "Image";
          lavapipeIcd = "${lib.getLib pkgs.mesa}/share/vulkan/icd.d/lvp_icd.${icdArch}.json";
          mesaEglVendor = "${lib.getLib pkgs.mesa}/share/glvnd/egl_vendor.d/50_mesa.json";
        in
        {
          default = pkgs.mkShell {
            nativeBuildInputs = [
              pkgs.pkg-config
              pkgs.qemu_test
              pkgs.cargo-nextest
            ];
            buildInputs = linuxLibs ++ gpuLibs;
            VK_DRIVER_FILES = lavapipeIcd;
            VK_ICD_FILENAMES = lavapipeIcd;
            __EGL_VENDOR_LIBRARY_FILENAMES = mesaEglVendor;
            GALLIUM_OVERRIDE_CPU_CAPS = "avx";
            WGPU_EXTERNAL_FRAME_GUEST_KERNEL = "${self.packages.${system}.guest-kernel}/${kernelImage}";
            WGPU_EXTERNAL_FRAME_GUEST_INITRD = "${self.packages.${system}.guest-initrd}";
            WGPU_EXTERNAL_FRAME_GUEST_NEXTEST = "${pkgs.cargo-nextest}/bin/cargo-nextest";
            NIX_LDFLAGS = rpathFlags (linuxRpathLibs ++ gpuRpathLibs);
          };

          linux = pkgs.mkShell {
            nativeBuildInputs = [ pkgs.pkg-config ];
            buildInputs = linuxLibs;
            WGPU_EXTERNAL_FRAME_NIX_RPATH_LDFLAGS = rpathFlags linuxRpathLibs;
          };

          gpu = pkgs.mkShell {
            nativeBuildInputs = [ pkgs.pkg-config ];
            buildInputs = gpuLibs;
            WGPU_EXTERNAL_FRAME_NIX_MESA_LIB = "${lib.getLib pkgs.mesa}";
            WGPU_EXTERNAL_FRAME_NIX_RPATH_LDFLAGS = rpathFlags gpuRpathLibs;
            GALLIUM_OVERRIDE_CPU_CAPS = "avx";
          };

          guest = pkgs.mkShellNoCC {
            packages = [
              pkgs.qemu_test
              pkgs.cargo-nextest
            ];
            WGPU_EXTERNAL_FRAME_GUEST_KERNEL = "${self.packages.${system}.guest-kernel}/${kernelImage}";
            WGPU_EXTERNAL_FRAME_GUEST_INITRD = "${self.packages.${system}.guest-initrd}";
            WGPU_EXTERNAL_FRAME_GUEST_NEXTEST = "${pkgs.cargo-nextest}/bin/cargo-nextest";
          };
        }
      );
    };
}
