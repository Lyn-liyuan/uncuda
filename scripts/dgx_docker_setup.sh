#!/usr/bin/env bash
# Provision a persistent NVIDIA Docker container for Uncuda on a discrete dGPU server (e.g. Tesla V100)
# with 100% of workspaces, weights, toolchains, build caches, and temp directories bind-mounted under /raid.
#
# Usage:
#   UNCUDA_RAID_DIR=/raid/uncuda UNCUDA_DOCKER_IMAGE=nvidia/cuda:12.1.1-devel-ubuntu22.04 \
#     ./scripts/dgx_docker_setup.sh user@dgx-host
set -euo pipefail

TARGET_HOST="${1:-${UNCUDA_DGX_SSH:-user@dgx-host}}"
RAID_ROOT="${UNCUDA_RAID_DIR:-/raid/uncuda}"
CONTAINER_NAME="${UNCUDA_CONTAINER_NAME:-uncuda-dgx-v100}"
DOCKER_IMAGE="${UNCUDA_DOCKER_IMAGE:-nvidia/cuda:12.1.1-devel-ubuntu22.04}"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3)

echo "=== [1/3] Creating /raid directory hierarchy on ${TARGET_HOST}:${RAID_ROOT} (zero rootfs usage) ==="
ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "timeout 60 bash -c '
  set -euo pipefail
  mkdir -p \
    \"${RAID_ROOT}/workspace\" \
    \"${RAID_ROOT}/target\" \
    \"${RAID_ROOT}/rust/rustup\" \
    \"${RAID_ROOT}/rust/cargo\" \
    \"${RAID_ROOT}/python\" \
    \"${RAID_ROOT}/cache\" \
    \"${RAID_ROOT}/home\" \
    \"${RAID_ROOT}/tmp\"
  df -h / /raid || df -h \"${RAID_ROOT}\"
'"

echo "=== [2/3] Launching persistent NVIDIA Docker container (${CONTAINER_NAME}) mapped to ${RAID_ROOT} ==="
ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "timeout 120 bash -c '
  set -euo pipefail
  HOST_UID=\$(id -u)
  HOST_GID=\$(id -g)
  if docker ps -a --format \"{{.Names}}\" | grep -Fxq \"${CONTAINER_NAME}\"; then
    docker start \"${CONTAINER_NAME}\" >/dev/null
    echo \"Container ${CONTAINER_NAME} already exists and is running.\"
  else
    docker run -d \
      --name \"${CONTAINER_NAME}\" \
      --restart unless-stopped \
      --gpus all \
      --ipc=host \
      --user \"\${HOST_UID}:\${HOST_GID}\" \
      -w /workspace \
      -e HOME=/raid_cache/home \
      -e TMPDIR=/tmp \
      -e CARGO_TARGET_DIR=/raid_cache/target \
      -e RUSTUP_HOME=/raid_cache/rustup \
      -e CARGO_HOME=/raid_cache/cargo \
      -e XDG_CACHE_HOME=/raid_cache/cache \
      -e PYTHONUSERBASE=/raid_cache/python \
      -v \"${RAID_ROOT}/workspace:/workspace\" \
      -v \"${RAID_ROOT}/target:/raid_cache/target\" \
      -v \"${RAID_ROOT}/rust/rustup:/raid_cache/rustup\" \
      -v \"${RAID_ROOT}/rust/cargo:/raid_cache/cargo\" \
      -v \"${RAID_ROOT}/python:/raid_cache/python\" \
      -v \"${RAID_ROOT}/cache:/raid_cache/cache\" \
      -v \"${RAID_ROOT}/home:/raid_cache/home\" \
      -v \"${RAID_ROOT}/tmp:/tmp\" \
      \"${DOCKER_IMAGE}\" \
      sleep infinity
  fi
'"

echo "=== [3/3] Ensuring Rust stable + nightly (x86_64-unknown-linux-musl + nvptx64-nvidia-cuda) inside /raid ==="
ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "timeout 600 docker exec \"${CONTAINER_NAME}\" bash -c '
  set -euo pipefail
  export PATH=\"/raid_cache/cargo/bin:/usr/local/cuda/bin:\$PATH\"
  if ! command -v rustup >/dev/null 2>&1; then
    curl --proto \"=https\" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --no-modify-path --default-toolchain stable
  fi
  rustup target add x86_64-unknown-linux-musl aarch64-unknown-linux-musl
  rustup component add llvm-tools
  rustup toolchain install nightly --profile minimal
  rustup target add --toolchain nightly x86_64-unknown-linux-musl nvptx64-nvidia-cuda
  rustup component add --toolchain nightly rust-src llvm-tools
  rustc --version
  rustc +nightly --version
  ptxas --version
'"

echo "=== Persistent container ${CONTAINER_NAME} ready under ${RAID_ROOT} ==="
