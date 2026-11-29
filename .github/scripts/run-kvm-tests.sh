#!/usr/bin/env bash
set -euo pipefail

# Runs an archived nextest suite inside a minimal QEMU/KVM guest booted with the
# locked Nix kernel (`CONFIG_UDMABUF=y` + `vkms` module) and host `/nix/store`
# mounted read-only via virtio-9p.

workspace="$(pwd)"
archive_file="${1:-target/nextest-tests.tar.zst}"

: "${WGPU_EXTERNAL_FRAME_GUEST_KERNEL:?WGPU_EXTERNAL_FRAME_GUEST_KERNEL must be set}"
: "${WGPU_EXTERNAL_FRAME_GUEST_INITRD:?WGPU_EXTERNAL_FRAME_GUEST_INITRD must be set}"
: "${WGPU_EXTERNAL_FRAME_GUEST_NEXTEST:?WGPU_EXTERNAL_FRAME_GUEST_NEXTEST must be set}"
: "${VK_DRIVER_FILES:?VK_DRIVER_FILES must be set}"
: "${VK_ICD_FILENAMES:?VK_ICD_FILENAMES must be set}"
: "${__EGL_VENDOR_LIBRARY_FILENAMES:?__EGL_VENDOR_LIBRARY_FILENAMES must be set}"

if [ ! -f "${archive_file}" ]; then
  echo "error: test archive not found at ${archive_file}" >&2
  exit 1
fi

mkdir -p "${workspace}/target"
rm -f "${workspace}/target/guest-exit-code" "${workspace}/target/guest-run.sh"

cat > "${workspace}/target/guest-run.sh" <<EOF
#!/bin/sh
set -eu
export HOME=/tmp
export XDG_RUNTIME_DIR=/tmp
export TMPDIR=/tmp
export VK_DRIVER_FILES=$(printf '%q' "${VK_DRIVER_FILES}")
export VK_ICD_FILENAMES=$(printf '%q' "${VK_ICD_FILENAMES}")
export __EGL_VENDOR_LIBRARY_FILENAMES=$(printf '%q' "${__EGL_VENDOR_LIBRARY_FILENAMES}")
export GALLIUM_OVERRIDE_CPU_CAPS=$(printf '%q' "${GALLIUM_OVERRIDE_CPU_CAPS:-avx}")
export NEXTEST_HIDE_PROGRESS_BAR=1
export RUST_BACKTRACE=1

test -c /dev/udmabuf
ls /dev/dri/card* >/dev/null
cd /work
exec $(printf '%q' "${WGPU_EXTERNAL_FRAME_GUEST_NEXTEST}") nextest run \\
  --archive-file $(printf '%q' "${archive_file}") \\
  --workspace-remap /work \\
  --no-tests warn
EOF
chmod 0755 "${workspace}/target/guest-run.sh"

accel_args=()
if [ -r /dev/kvm ] && [ -w /dev/kvm ]; then
  accel_args=(-enable-kvm -cpu host)
else
  echo "warning: /dev/kvm is not accessible; falling back to TCG emulation" >&2
  accel_args=(-accel tcg -cpu max)
fi

timeout 900 qemu-system-x86_64 \
  "${accel_args[@]}" \
  -m 4G \
  -smp 2 \
  -nodefaults \
  -nographic \
  -no-reboot \
  -serial stdio \
  -monitor none \
  -kernel "${WGPU_EXTERNAL_FRAME_GUEST_KERNEL}" \
  -initrd "${WGPU_EXTERNAL_FRAME_GUEST_INITRD}" \
  -append "console=ttyS0 panic=-1 quiet" \
  -fsdev local,id=nixstore,path=/nix/store,security_model=none,readonly=on \
  -device virtio-9p-pci,fsdev=nixstore,mount_tag=nixstore \
  -fsdev local,id=work,path="${workspace}",security_model=none \
  -device virtio-9p-pci,fsdev=work,mount_tag=work

if [ ! -f "${workspace}/target/guest-exit-code" ]; then
  echo "error: guest exited without writing target/guest-exit-code" >&2
  exit 1
fi

exit_code="$(cat "${workspace}/target/guest-exit-code")"
rm -f "${workspace}/target/guest-exit-code" "${workspace}/target/guest-run.sh"
exit "${exit_code}"
