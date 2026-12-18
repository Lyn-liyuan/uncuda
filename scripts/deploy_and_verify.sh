#!/usr/bin/env bash
set -euo pipefail

TARGET_HOST="${1:-${UNCUDA_SSH:-user@jetson-host}}"
BIN_LOCAL="target/aarch64-unknown-linux-musl/release/uncuda"
REMOTE_DIR="/tmp/uncuda-verify"
WEIGHTS_LOCAL="${RFDETR_WEIGHTS:-weights/rf-detr-nano.rfdw}"
IMAGE_LOCAL="${RFDETR_IMAGE:-outputs/input.ppm}"
GOLDEN_LOCAL="${RFDETR_GOLDEN:-outputs/pytorch_golden.json}"
UNCUDA_CMD="${UNCUDA_CMD:-detect}"
UNCUDA_EXTRA_ARGS="${UNCUDA_EXTRA_ARGS:-}"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=3)

echo "=== [1/4] Building pure-static aarch64-unknown-linux-musl binary (uncuda) ==="
cargo build --release --target aarch64-unknown-linux-musl -p uncuda

echo "=== [2/4] Deploying static binary to ${TARGET_HOST}:${REMOTE_DIR} ==="
ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "mkdir -p '${REMOTE_DIR}'"
scp -q "${SSH_OPTS[@]}" "${BIN_LOCAL}" "${TARGET_HOST}:${REMOTE_DIR}/uncuda"

if [[ -f "${WEIGHTS_LOCAL}" && -f "${IMAGE_LOCAL}" ]]; then
  echo "=== [2b/4] Uploading .rfdw weights & verification image ==="
  scp -q "${SSH_OPTS[@]}" "${WEIGHTS_LOCAL}" "${TARGET_HOST}:${REMOTE_DIR}/model.rfdw"
  scp -q "${SSH_OPTS[@]}" "${IMAGE_LOCAL}" "${TARGET_HOST}:${REMOTE_DIR}/input.ppm"
  if [[ -f "${GOLDEN_LOCAL}" ]]; then
    scp -q "${SSH_OPTS[@]}" "${GOLDEN_LOCAL}" "${TARGET_HOST}:${REMOTE_DIR}/golden.json"
  fi
fi

echo "=== [3/4] Auditing Zero-CUDA / Zero-libc static ELF & running GPU verification on ${TARGET_HOST} ==="
ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "timeout 120 bash -c \"
  set -euo pipefail
  chmod +x '${REMOTE_DIR}/uncuda'
  echo '--- [ELF / ldd Audit] ---'
  file '${REMOTE_DIR}/uncuda'
  (ldd '${REMOTE_DIR}/uncuda' 2>&1 || true)
  echo ''
  env -i '${REMOTE_DIR}/uncuda' probe
  echo ''
  env -i '${REMOTE_DIR}/uncuda' single
  echo ''
  env -i '${REMOTE_DIR}/uncuda' saxpy
  if [[ -f '${REMOTE_DIR}/model.rfdw' && -f '${REMOTE_DIR}/input.ppm' ]]; then
    echo ''
    GOLDEN_ARG=''
    if [[ -f '${REMOTE_DIR}/golden.json' ]]; then GOLDEN_ARG='--golden ${REMOTE_DIR}/golden.json'; fi
    cat '${REMOTE_DIR}/model.rfdw' '${REMOTE_DIR}/input.ppm' > /dev/null
    env -i '${REMOTE_DIR}/uncuda' ${UNCUDA_CMD} \\
      --weights '${REMOTE_DIR}/model.rfdw' \\
      --image '${REMOTE_DIR}/input.ppm' \\
      --out '${REMOTE_DIR}/vis.png' \\
      \\\${GOLDEN_ARG} \\
      --threshold 0.30 \\
      --warmup 2 \\
      --iters 5 \\
      ${UNCUDA_EXTRA_ARGS}
  fi
  rm -rf '${REMOTE_DIR}'
\""

echo "=== [4/4] Verification completed & remote temporary directory cleaned ==="
