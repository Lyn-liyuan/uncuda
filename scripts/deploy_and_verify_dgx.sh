#!/usr/bin/env bash
# Sync Uncuda to a /raid-backed NVIDIA Docker container on an x86_64 dGPU host (e.g. Tesla V100 sm_70),
# compile the 100% static x86_64-unknown-linux-musl binary + bare sm_70 SASS kernels, and run full
# Zero-CUDA hardware bring-up, ELF/ldd zero-dependency audit, and PyTorch FP32 Golden verification.
#
# Usage:
#   UNCUDA_RAID_DIR=/raid/uncuda UNCUDA_GPU_INDEX=0 ./scripts/deploy_and_verify_dgx.sh user@dgx-host
set -euo pipefail

TARGET_HOST="${1:-${UNCUDA_DGX_SSH:-user@dgx-host}}"
RAID_ROOT="${UNCUDA_RAID_DIR:-/raid/uncuda}"
CONTAINER_NAME="${UNCUDA_CONTAINER_NAME:-uncuda-dgx-v100}"
GPU_INDEX="${UNCUDA_GPU_INDEX:-0}"
SM_ARCH="${UNCUDA_SM_ARCH:-sm_70}"
VARIANTS="${UNCUDA_VARIANTS:-nano small medium large seg-nano seg-small seg-medium seg-large}"
WARMUP="${UNCUDA_WARMUP:-15}"
ITERS="${UNCUDA_ITERS:-20}"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=3)

echo "=== [1/4] Syncing Uncuda source tree to ${TARGET_HOST}:${RAID_ROOT}/workspace ==="
rsync -az --delete \
  --exclude '.git' \
  --exclude 'target' \
  --exclude 'weights' \
  --exclude 'outputs' \
  -e "ssh ${SSH_OPTS[*]}" \
  ./ "${TARGET_HOST}:${RAID_ROOT}/workspace/"

echo "=== [2/4] Building static x86_64-unknown-linux-musl binary (${SM_ARCH} bare SASS) inside ${CONTAINER_NAME} ==="
ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "timeout 300 docker exec \"${CONTAINER_NAME}\" bash -c '
  set -euo pipefail
  export PATH=\"/raid_cache/cargo/bin:/usr/local/cuda/bin:\$PATH\"
  export UNCUDA_SM_ARCH=\"${SM_ARCH}\"
  cargo test --workspace
  cargo build --release --target x86_64-unknown-linux-musl -p uncuda
  BIN=/raid_cache/target/x86_64-unknown-linux-musl/release/uncuda
  ls -lh \"\$BIN\"
  (file \"\$BIN\" 2>/dev/null || readelf -h \"\$BIN\" | grep -E \"Class:|Type:|Machine:\")
  (ldd \"\$BIN\" 2>&1 || true)
'"

echo "=== [3/4] Running Zero-libcuda.so dGPU RM+UVM+Volta hardware bring-up (GPU #${GPU_INDEX}) ==="
ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "timeout 120 docker exec \"${CONTAINER_NAME}\" bash -c '
  set -euo pipefail
  BIN=/raid_cache/target/x86_64-unknown-linux-musl/release/uncuda
  env -i UNCUDA_GPU_INDEX=\"${GPU_INDEX}\" \"\$BIN\" probe
  echo \"\"
  env -i UNCUDA_GPU_INDEX=\"${GPU_INDEX}\" \"\$BIN\" single
  echo \"\"
  env -i UNCUDA_GPU_INDEX=\"${GPU_INDEX}\" \"\$BIN\" saxpy
'"

echo "=== [4/4] Running end-to-end RF-DETR & RF-DETR-Seg verification on GPU #${GPU_INDEX} ==="
ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "timeout 600 docker exec \"${CONTAINER_NAME}\" bash -c '
  set -euo pipefail
  BIN=/raid_cache/target/x86_64-unknown-linux-musl/release/uncuda
  mkdir -p /workspace/outputs/v100_verified
  for v in ${VARIANTS}; do
    W=\"/workspace/weights/rf-detr-\${v}.rfdw\"
    IMG=\"/workspace/outputs/input.ppm\"
    if [[ ! -f \"\$W\" || ! -f \"\$IMG\" ]]; then
      echo \"[skip] \${v} (missing \$W or \$IMG)\"
      continue
    fi
    G=\"/workspace/outputs/\${v}/pytorch_golden.json\"
    if [[ \"\${v}\" == \"nano\" && ! -f \"\$G\" && -f \"/workspace/outputs/pytorch_golden.json\" ]]; then
      G=\"/workspace/outputs/pytorch_golden.json\"
    fi
    GOLDEN_ARG=\"\"
    if [[ -f \"\$G\" ]]; then GOLDEN_ARG=\"--golden \$G\"; fi
    echo \"\"
    echo \"================ [V100 Verify: rf-detr-\${v}] ================\"
    env -i UNCUDA_GPU_INDEX=\"${GPU_INDEX}\" \"\$BIN\" detect \
      --weights \"\$W\" \
      --image \"\$IMG\" \
      --out \"/workspace/outputs/v100_verified/rf-detr-\${v}-v100.png\" \
      \$GOLDEN_ARG \
      --threshold 0.30 \
      --warmup \"${WARMUP}\" \
      --iters \"${ITERS}\" \
      --profile
  done
'"

echo "=== All V100 container verifications completed cleanly ==="
