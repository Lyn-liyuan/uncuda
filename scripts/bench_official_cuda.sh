#!/usr/bin/env bash
# End-to-End Single-Frame Silicon Benchmark: Zero-CUDA `uncuda` vs Official NVIDIA CUDA Stack
#
# Every SSH/SCP invocation enforces strict connection & execution timeouts (`ConnectTimeout=5`,
# remote `timeout`) and cleans up remote temporary artifacts via `trap` to prevent hung sessions.

set -euo pipefail

TARGET_HOST="${1:-${UNCUDA_SSH:-user@jetson-host}}"
WITH_TRT="${WITH_TRT:-0}"
WARMUP="${WARMUP:-3}"
ITERS="${ITERS:-10}"

BIN_LOCAL="target/aarch64-unknown-linux-musl/release/uncuda"
WEIGHTS_LOCAL="${RFDETR_WEIGHTS:-weights/rf-detr-nano.rfdw}"
IMAGE_LOCAL="${RFDETR_IMAGE:-outputs/input.ppm}"
GOLDEN_LOCAL="${RFDETR_GOLDEN:-outputs/pytorch_golden.json}"
ONNX_LOCAL="${RFDETR_ONNX:-}"
REMOTE_DIR="/tmp/uncuda-cuda-bench"

SSH_OPTS=(-o ConnectTimeout=5 -o ServerAliveInterval=5 -o ServerAliveCountMax=3 -o BatchMode=yes)

run_with_timeout() {
  local sec="$1"
  shift
  perl -e 'alarm shift; exec @ARGV' "${sec}" "$@"
}

cleanup_remote() {
  run_with_timeout 15 ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" \
    "pkill -9 -x cuda_official_bench 2>/dev/null || true; rm -rf '${REMOTE_DIR}'" >/dev/null 2>&1 || true
}
trap cleanup_remote EXIT

echo "=== [1/4] Building pure-static Zero-CUDA binary (${BIN_LOCAL}) ==="
cargo build --release --target aarch64-unknown-linux-musl -p uncuda

echo "=== [2/4] Uploading benchmark bundle to ${TARGET_HOST}:${REMOTE_DIR} ==="
run_with_timeout 20 ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "rm -rf '${REMOTE_DIR}' && mkdir -p '${REMOTE_DIR}'"
run_with_timeout 90 scp -q "${SSH_OPTS[@]}" \
  "${BIN_LOCAL}" \
  "tools/cuda_official_bench.cu" \
  "${WEIGHTS_LOCAL}" \
  "${IMAGE_LOCAL}" \
  "${GOLDEN_LOCAL}" \
  "${TARGET_HOST}:${REMOTE_DIR}/"

TRT_NVCC_FLAGS=""
if [[ "${WITH_TRT}" == "1" ]]; then
  if [[ -z "${ONNX_LOCAL}" || ! -f "${ONNX_LOCAL}" ]]; then
    echo "ERROR: WITH_TRT=1 requires RFDETR_ONNX=<path-to-trt82-folded.onnx> (generate via tools/export_trt82_onnx.py)" >&2
    exit 1
  fi
  run_with_timeout 90 scp -q "${SSH_OPTS[@]}" "${ONNX_LOCAL}" "${TARGET_HOST}:${REMOTE_DIR}/rfdetr-nano.onnx"
  TRT_NVCC_FLAGS="-DUSE_TENSORRT -I/usr/include/aarch64-linux-gnu -L/usr/lib/aarch64-linux-gnu -lnvinfer -lnvonnxparser"
fi

echo "=== [3/4] Compiling Official CUDA + cuBLAS + cuDNN harness & running sequential benchmarks ==="
run_with_timeout 140 ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "timeout 120 bash -c '
set -euo pipefail
cd \"${REMOTE_DIR}\"
chmod +x ./uncuda
/usr/local/cuda/bin/nvcc -O3 -std=c++14 -arch=sm_53 -Xcompiler -Wno-deprecated-declarations \
  cuda_official_bench.cu -o cuda_official_bench \
  -lcudart -lcublas -lcudnn ${TRT_NVCC_FLAGS}
sync
cat ./uncuda ./cuda_official_bench rf-detr-nano.rfdw input.ppm pytorch_golden.json >/dev/null

echo \"\"
echo \"--- [A] Zero-CUDA Bare-SASS Static Single-Pushbuffer (uncuda) ---\"
env -i ./uncuda detect \
  --weights rf-detr-nano.rfdw \
  --image input.ppm \
  --out detected.png \
  --golden pytorch_golden.json \
  --threshold 0.30 \
  --warmup ${WARMUP} \
  --iters ${ITERS} \
  --profile

echo \"\"
echo \"--- [B] Official CUDA 10.2 + cuBLAS + cuDNN (Standard 3x Q/K/V) ---\"
./cuda_official_bench \
  --mode cublas \
  --weights rf-detr-nano.rfdw \
  --image input.ppm \
  --golden pytorch_golden.json \
  --threshold 0.30 \
  --warmup ${WARMUP} \
  --iters ${ITERS} \
  --profile

echo \"\"
echo \"--- [C] Official CUDA 10.2 + cuBLAS + cuDNN (Fused QKV) ---\"
./cuda_official_bench \
  --mode cublas \
  --qkv-fused \
  --weights rf-detr-nano.rfdw \
  --image input.ppm \
  --golden pytorch_golden.json \
  --threshold 0.30 \
  --warmup ${WARMUP} \
  --iters ${ITERS} \
  --profile
'"

if [[ "${SAVE_VIS:-0}" == "1" ]]; then
  run_with_timeout 20 scp -q "${SSH_OPTS[@]}" "${TARGET_HOST}:${REMOTE_DIR}/detected.png" "outputs/jetson_detected.png"
fi

if [[ "${WITH_TRT}" == "1" ]]; then
  echo "=== [3b/4] Running Official TensorRT 8.2 FP32 & FP16 benchmarks (build + clean runtime memory) ==="
  run_with_timeout 320 ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "timeout 300 bash -c '
set -euo pipefail
cd \"${REMOTE_DIR}\"
echo \"[TRT-FP32 Build Stage]\"
./cuda_official_bench \
  --mode trt-fp32 \
  --onnx rfdetr-nano.onnx \
  --trt-engine rfdetr-nano-fp32.engine \
  --image input.ppm \
  --threshold 0.30 \
  --warmup 0 \
  --iters 1 >/tmp/trt_fp32_build.log
grep -E \"engine_build|Physical Mem\" /tmp/trt_fp32_build.log || true
rm -f /tmp/trt_fp32_build.log
sync
cat rfdetr-nano-fp32.engine input.ppm pytorch_golden.json >/dev/null
echo \"\"
echo \"--- [D] Official TensorRT 8.2.1.9 (FP32 Deserialized Runtime) ---\"
./cuda_official_bench \
  --mode trt-fp32 \
  --trt-engine rfdetr-nano-fp32.engine \
  --image input.ppm \
  --golden pytorch_golden.json \
  --threshold 0.30 \
  --warmup ${WARMUP} \
  --iters ${ITERS}
rm -f rfdetr-nano-fp32.engine
'"
  run_with_timeout 340 ssh "${SSH_OPTS[@]}" "${TARGET_HOST}" "timeout 320 bash -c '
set -euo pipefail
cd \"${REMOTE_DIR}\"
echo \"[TRT-FP16 Build Stage]\"
./cuda_official_bench \
  --mode trt-fp16 \
  --onnx rfdetr-nano.onnx \
  --trt-engine rfdetr-nano-fp16.engine \
  --image input.ppm \
  --threshold 0.30 \
  --warmup 0 \
  --iters 1 >/tmp/trt_fp16_build.log
grep -E \"engine_build|Physical Mem\" /tmp/trt_fp16_build.log || true
rm -f /tmp/trt_fp16_build.log
sync
cat rfdetr-nano-fp16.engine input.ppm pytorch_golden.json >/dev/null
echo \"\"
echo \"--- [E] Official TensorRT 8.2.1.9 (FP16 Deserialized Runtime) ---\"
./cuda_official_bench \
  --mode trt-fp16 \
  --trt-engine rfdetr-nano-fp16.engine \
  --image input.ppm \
  --golden pytorch_golden.json \
  --threshold 0.30 \
  --warmup ${WARMUP} \
  --iters ${ITERS}
rm -f rfdetr-nano-fp16.engine
'"
fi

echo "=== [4/4] Benchmark completed & remote workspace cleaned ==="
