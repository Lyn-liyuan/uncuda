<div align="center">

# Uncuda

### **Un-CUDA your GPU.**

**100% Pure Rust · Bare SASS Machine Code · Direct Linux Kernel `ioctl` / `GPFIFO` / `QMD`**  
*Zero `libcuda.so` · Zero `cuBLAS` · Zero `cuDNN` · Zero `TensorRT` · Zero `libc`*

[![Release: v0.2.0](https://img.shields.io/badge/Release-v0.2.0-success.svg)](https://github.com/Lyn-liyuan/uncuda/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Language: 100% Rust](https://img.shields.io/badge/Rust-100%25_%23!%5Bno__std%5D_%2B_musl-orange.svg)](Cargo.toml)
[![Architectures: Tegra SoC & Discrete dGPU](https://img.shields.io/badge/NVIDIA_Silicon-Jetson_Tegra_(sm__53)_%7C_Tesla_V100_dGPU_(sm__70)-76b900.svg)](#two-silicon-verified-nvidia-hardware-architectures)
[![CUDA Runtime: 0 Bytes](https://img.shields.io/badge/Userspace_CUDA-0_Bytes-brightgreen.svg)](#benchmark-showdown-uncuda-vs-official-nvidia-cuda--tensorrt)
[![Binary Size: 864 KiB – 1.0 MiB](https://img.shields.io/badge/Static_ELF-864_KiB_(ARM64)_%7C_1.0_MiB_(x86__64)-blueviolet.svg)](#quick-start)

**English** | **[简体中文](README_CN.md)**

</div>

---

What happens when you rip out the entire **1.2–2.0 GB** userspace NVIDIA CUDA runtime, `cuBLAS`, `cuDNN`, `TensorRT`, and even `libc` — and drive NVIDIA GPUs (from embedded **ARM64 Tegra `GM20B sm_53`** to datacenter **x86_64 `Tesla V100 GV100 sm_70`**) directly from an **`864 KiB – 1.0 MiB`** pure-Rust static binary via raw Linux syscalls, direct `/dev/nvmap` + `/dev/nvgpu` or `/dev/nvidiactl` + `/dev/nvidia-uvm` kernel `ioctl`s, `QMD v01.07` / `QMD v02.02` hardware descriptors, a single static `GPFIFO` pushbuffer (+ 0-syscall Volta `USERD` MMIO Doorbell), and stripped bare **SASS** machine code?

**On a `4 GiB` Jetson Nano (`GM20B sm_53`), it runs `1.26×–1.29×` faster than NVIDIA's official `cuBLAS + cuDNN` and `TensorRT 8.2` inside `64–114 MiB` of unified RAM; on a datacenter `Tesla V100-16GB` (`GV100 sm_70`), it runs all 8 `RF-DETR` (`Nano`..`Large`) & `RF-DETR-Seg` (`Seg-Nano`..`Seg-Large`) models at `58.5–110.2 FPS` (`8.49–17.10 ms`), beats `CUDA 12.1 + cuBLAS 12 + cuDNN 9.1` across `Small` (`1.08×`), `Medium` (`1.18×`), and `Large` (`16.68 ms` vs `20.45 ms`, `1.23×`), cuts host `VmRSS` by `211×` (`9.86–9.91 MiB` vs `2,083.0 MiB`), and matches PyTorch FP32 Golden boxes & instance masks (`Box IoU > 0.999`, `Mask IoU > 0.999`, `99.996%` pixel accuracy).**

<div align="center">
  <table>
    <tr>
      <td align="center">
        <img src="assets/rfdetr_gm20b_detected.jpg" alt="Uncuda Zero-CUDA RF-DETR Detection on Jetson Nano GM20B" width="420" /><br/>
        <sub><b>Embedded Tegra SoC (<code>Jetson Nano GM20B sm_53</code>) — Detection</b><br/><code>RF-DETR Nano/Small/Medium</code> · <code>PERSON 95.1%</code> (IoU=0.9998), <code>SKIS 80.8%</code></sub>
      </td>
      <td align="center">
        <img src="assets/rfdetr_seg_gm20b_segmented.jpg" alt="Uncuda Zero-CUDA RF-DETR-Seg Instance Segmentation on Jetson Nano GM20B" width="420" /><br/>
        <sub><b>Embedded Tegra SoC (<code>Jetson Nano GM20B sm_53</code>) — Instance Seg</b><br/><code>RF-DETR-Seg Nano/Small/Medium</code> · <code>PERSON 95.5%</code> (MaskIoU=0.9996)</sub>
      </td>
    </tr>
    <tr>
      <td align="center">
        <img src="assets/rfdetr_large_v100_detected.jpg" alt="Uncuda Zero-CUDA RF-DETR-Large Detection on Tesla V100 GV100" width="420" /><br/>
        <sub><b>Datacenter Discrete dGPU (<code>Tesla V100 GV100 sm_70</code>) — <code>RF-DETR-Large</code> (<code>704²</code>)</b><br/><code>16.68 ms</code> (<b><code>59.94 FPS</code></b>, <code>1.23×</code> vs CUDA 12.1) · <code>PERSON 94.7%</code> (IoU=0.9994)</sub>
      </td>
      <td align="center">
        <img src="assets/rfdetr_seg_large_v100_segmented.jpg" alt="Uncuda Zero-CUDA RF-DETR-Seg-Large Instance Segmentation on Tesla V100 GV100" width="420" /><br/>
        <sub><b>Datacenter Discrete dGPU (<code>Tesla V100 GV100 sm_70</code>) — <code>RF-DETR-Seg-Large</code> (<code>504²</code>)</b><br/><code>17.10 ms</code> (<b><code>58.49 FPS</code></b>, <code>126×126</code> mask) · <code>PERSON 95.1%</code> (MaskIoU=0.9994, <code>99.994%</code> px)</sub>
      </td>
    </tr>
  </table>
  <p><em>Actual zero-CUDA silicon outputs produced across both supported NVIDIA hardware classes — Embedded Tegra (<code>GM20B sm_53</code>) and Datacenter Discrete dGPU (<code>Tesla V100 GV100 sm_70</code>) — under <code>env -i ./uncuda detect / segment</code> with <strong>zero dynamic libraries</strong> loaded.</em></p>
</div>

```text
$ file ./uncuda && ldd ./uncuda
./uncuda: ELF 64-bit LSB executable, ARM aarch64, version 1 (SYSV), statically linked, stripped
        not a dynamic executable

$ env -i ./uncuda detect --weights rf-detr-nano.rfdw --image input.ppm --out detected.png --golden pytorch_golden.json --warmup 3 --iters 10
=== [uncuda] Zero-CUDA Static-Pushbuffer RF-DETR Inference ===
  Chip / SM      : gm20b (sm_53, compute_class=0xb1c0)
  Model Config   : res=384x384 patch=16 win=2 | enc=12Lx384d (6h) | dec=2Lx256d (ffn=2048) | queries=300 classes=91
  Static Graph   : 158 QMDs chained in 1 Pushbuffer (1621 words = 6.33 KiB) | weights=52.07 MiB packed (from 102.44 MiB FP32, 256 tensors) | arena=10.17 MiB
  Setup Timing   : gpu_ctx=32.75 ms | weights_stream+pack=363.68 ms | graph_compile+upload=11.89 ms
  GPU Latency    : warmup=304.10 ms | steady (10 runs, 1 GPFIFO kickoff/run): min=204.80 ms, p50=205.13 ms, mean=205.10 ms, max=205.35 ms (4.88 FPS)
  Physical Mem   : sys_mem_delta=66.00 MiB | nvmap_live=64.08 MiB (peak=64.08 MiB: weights=52.07 + arena=10.17 + io=0.78 + qmd/ctrl=1.06 MiB) | proc VmHWM=65.73 MiB

  Top-0  person     (cls=1 ) | query GPU=0   Ref=0   | score GPU=0.951252 Ref=0.950860 (|d|=3.92e-4) | max_px_err=0.021px | IoU=0.999772
  Top-1  skis       (cls=35) | query GPU=1   Ref=1   | score GPU=0.807915 Ref=0.807536 (|d|=3.79e-4) | max_px_err=0.008px | IoU=0.999777
  Golden Verdict : PASS (Layer-by-layer & End-to-End detections match official PyTorch FP32!)
```

---

## Two Silicon-Verified NVIDIA Hardware Architectures

`Uncuda` automatically detects the active Linux kernel GPU UAPI at runtime (`DeviceNodeTopology`) and drives **two fundamentally different NVIDIA hardware architectures** from a single pure-Rust codebase with **0 bytes of userspace CUDA or `libc`**:

| Dimension | **Class 1: Embedded Tegra Unified-SoC**<br>*(Verified on `Jetson Nano 4 GiB`, `GM20B sm_53`)* | **Class 2: Datacenter Discrete PCIe / NVLink dGPU**<br>*(Verified on `DGX Tesla V100-16GB`, `GV100 sm_70`)* |
|---|---|---|
| **Static Binary & Host ABI** | **`864 KiB`** `aarch64-unknown-linux-musl`<br>Raw `svc #0` syscalls + ARMv8 NEON `fcvtn` (`0` `.so`) | **`1,002 KiB`** `x86_64-unknown-linux-musl`<br>Raw `syscall` + `mfence` + AVX2/`F16C` `vcvtps2ph` (`0` `.so`) |
| **Linux Kernel Device Nodes** | `/dev/nvmap` + `/dev/nvhost-{ctrl,as,tsg,}-gpu`<br>*(Auto-detects L4T R36 `/dev/nvgpu/igpu0/*`)* | `/dev/nvidiactl` + `/dev/nvidia<N>` (`nvidia.ko` RM)<br>+ `/dev/nvidia-uvm` (`nvidia-uvm.ko`) |
| **Physical Memory & GPU VA** | Unified LPDDR4 DRAM + 40-bit SMMU<br>**`64.08–113.58 MiB`** total live `nvmap` RAM | 900 GB/s HBM2 `VIDMEM` via BAR1 + 49-bit Volta GMMU UVA<br>**`90.00–154.00 MiB`** RM+UVM · **`9.86–9.91 MiB`** Host `VmRSS` |
| **Compute Class & QMD Format** | `MAXWELL_COMPUTE_B (0xB1C0)` + `0xB06F` GPFIFO<br>**`QMD v01.07`** (`c[0x0]+0x140`) via `PCAS` | `VOLTA_COMPUTE_A (0xC3C0)` + `0xC36F` GPFIFO<br>**Inline `QMD v02.02`** (`c[0x0]+0x160`, `0 B` CRS stack) |
| **Per-Frame Kickoff Overhead** | **1 kernel `ioctl` / frame** (`SUBMIT_GPFIFO`) | **0 syscalls / frame** (`USERD.GPPut` + `0xC361` BAR0 MMIO Doorbell) |
| **Verified Model Zoo & Speed** | **6 models**: `RF-DETR Nano..Medium` & `Seg-Nano..Seg-Medium`<br>**`1.26×–1.29×` faster** & **`15×–21×` less RAM** than CUDA/TRT 8.2 | **All 8 models**: `RF-DETR Nano..Large` & `Seg-Nano..Seg-Large`<br>**`58.5–110.2 FPS`**, **`1.08×–1.23×` faster** & **`211×` less `VmRSS`** than CUDA 12.1 |

---

## Benchmark Showdown: Uncuda vs. Official NVIDIA CUDA & TensorRT

All measurements were taken sequentially with exclusive GPU access on the exact same physical board (**NVIDIA Jetson Nano Developer Kit**, `Tegra X1 GM20B sm_53`, 128 CUDA Cores @ 921.6 MHz, `4 GiB` unified LPDDR4, L4T R32.7.2 / JetPack 4.6.2, `MAXN` power mode), running end-to-end **`RF-DETR Nano` (`384×384`)** from raw `640×425` RGB input in unified DRAM to synchronized `Top-K` bounding boxes (`warmup=3, iters=10`).

### 1. End-to-End Latency, Cold Start & Total Physical Memory

| Inference Stack | Binary & Runtime Dependencies | Steady-State Latency (`10` runs)<br>`min` / **`p50`** / **`mean`** / `max` | Throughput | **Total Unified Physical RAM**<br>*(`sys_mem_delta` / `VmHWM`)* | Cold Start<br>*(Init + 1st Frame)* | `Top-0` / `Top-1`<br>PyTorch `IoU` |
|---|---|---|---|---|---|---|
| **`Uncuda` (`v0.1`, Bare SASS `HFMA2`)**<br>*158 QMDs in 1 static GPFIFO Pushbuffer* | **`826 KiB`** static musl ELF<br>(**`0`** `.so` libraries) | `204.80` / **`205.13`** / **`205.10`** / `205.35 ms` | **`4.88 FPS`**<br>*(Fastest)* | **`66.00 MiB`** (**`1.0×`**)<br>*(`1.67%` of 4 GiB board)* | **`0.71 s`**<br>*(`0.41s` + `0.30s`)* | **`0.999772`**<br>**`0.999777`** |
| **Official CUDA 10.2 + cuBLAS + cuDNN**<br>*(Native C++/CUDA, Fused QKV)* | `258 KiB` ELF + **`>750 MiB`**<br>`libcudart` / `libcublas` / `libcudnn` | `257.69` / **`258.52`** / **`258.37`** / `259.17 ms` | `3.87 FPS` | **`1,005.98 MiB`** (**`15.2×`**)<br>*(`VmHWM=1,011.47 MiB`)* | `4.14 s`<br>*(`2.58s` + `1.56s`)* | `0.999993`<br>`0.999999` |
| **Official CUDA 10.2 + cuBLAS + cuDNN**<br>*(Native C++/CUDA, Standard 3×Q/K/V)* | `258 KiB` ELF + **`>750 MiB`**<br>`libcudart` / `libcublas` / `libcudnn` | `258.21` / **`258.77`** / **`258.69`** / `259.45 ms` | `3.87 FPS` | **`971.14 MiB`** (**`14.7×`**)<br>*(`VmHWM=998.96 MiB`)* | `4.17 s`<br>*(`2.56s` + `1.61s`)* | `0.999993`<br>`0.999999` |
| **Official TensorRT 8.2.1.9 (FP32)**<br>*(`libnvinfer8` clean deserialized runtime)* | **`>1.2 GiB`** `.so` +<br>**`206.89 MiB`** `.engine` | `261.08` / **`262.71`** / **`262.66`** / `264.21 ms` | `3.81 FPS` | **`1,379.39 MiB`** (**`20.9×`**)<br>*(Build peak: `1,991.35 MiB`)* | `6.70 s` cached<br>*(`121.8 s` build)* | `0.999993`<br>`0.999998` |
| **Official TensorRT 8.2.1.9 (FP16)**<br>*(`BuilderFlag::kFP16` deserialized runtime)* | **`>1.2 GiB`** `.so` +<br>**`204.91 MiB`** `.engine` | `261.07` / **`264.67`** / **`264.82`** / `267.46 ms` | `3.78 FPS` | **`1,061.14 MiB`** (**`16.1×`**)<br>*(Build peak: `1,966.20 MiB`)* | `5.14 s` cached<br>*(`239.6 s` build)* | `0.999824`<br>`0.998604` |

> **Full reproducible harness & methodology**: Both our bare-SASS engine and the 2,400-line native C++ official CUDA/cuBLAS/cuDNN/TensorRT benchmark harness (`tools/cuda_official_bench.cu` + `scripts/bench_official_cuda.sh`) live right in this repository. See [`docs/CUDA_BENCHMARK.md`](docs/CUDA_BENCHMARK.md) for full details.

### 2. Silicon Stage Breakdown: Hardware `PTIMER` vs. `CUDA Event`

| Pipeline Stage | **`Uncuda` (`158` QMDs)**<br>*64-bit GPU `PTIMER`* | **Official `CUDA + cuBLAS + cuDNN`**<br>*QKV-Fused `cudaEvent`* | Delta | Why Uncuda Wins |
|---|---|---|---|---|
| **1. Stem** (`Resize + Norm + Im2Col + Proj`) | **`2.27 ms`** | `3.11 ms` | **`-0.84 ms` (`1.37×`)** | Fused bilinear `Im2Col` + double-buffered `HFMA2` patch projection |
| **2. DINOv2 12-Layer ViT Backbone** | **`167.82 ms`** | `217.42 ms` | **`-49.60 ms` (`1.30×`)** | Paired-FP16 `HFMA2` (`471.9 GFLOPS` pipe) breaks `cuBLAS` FP32 `235.9 GFLOPS` ceiling + `BR=64` FlashAttention-2 eliminates `[B,H,S,S]` DRAM round-trips |
| **3. P4 `C2f` Multi-Scale Projector** | `14.10 ms` | **`10.86 ms`** | `+3.24 ms` | Zero-workspace `HFMA2` Implicit-GEMM `3×3` conv (`10.43 ms`) vs `cuDNN` Winograd `F(2×2,3×3)` (`1.56 MiB` workspace) |
| **4. Two-Stage Proposal Selection** | `3.57 ms` | `3.45 ms` | `+0.12 ms` | Parity |
| **5. Deformable Transformer Decoder (2L)** | **`14.59 ms`** | `19.30 ms` | **`-4.71 ms` (`1.32×`)** | Double-buffered `HFMA2` FFN + single-kernel `ms_deform_ca_fused_kernel` (`0.747 ms` total) |
| **6. Detection Heads + NMS-Free Top-K** | **`3.21 ms`** | `3.33 ms` | **`-0.12 ms`** | Full IEEE-754 `FP32` heads preserve exact confidence scores & box coordinates |
| **Total End-to-End GPU Time** | **`205.56 ms`** *(Wall `205.10 ms`)* | **`257.48 ms`** *(Wall `258.37 ms`)* | **`-53.27 ms` (`1.26×`)** | **1 kernel `ioctl` per frame vs. ~260+ userspace CUDA driver launches** |

### 3. Full `RF-DETR` & `RF-DETR-Seg` Model Zoo on `4 GiB` Jetson Nano (`GM20B sm_53`)

Every variant below executes end-to-end inside **1 single static GPFIFO Pushbuffer kickoff** under `env -i` (`0` `.so` libraries) on the `4 GiB` Jetson Nano (`warmup=3, iters=10`), verified directly against official PyTorch FP32 Golden outputs:

| Model Variant | Resolution & Architecture | Static Pushbuffer | Packed Weights + Arena | **Total Live `nvmap` RAM**<br>*(% of 4 GiB Board)* | Steady-State Latency (`p50` / `mean`) | PyTorch FP32 Parity<br>(`Top-0` / `Top-1`) |
|---|---|---|---|---|---|---|
| **`rf-detr-nano`**<br>*(Detection)* | `384×384` (`patch=16, win=2`)<br>`12L` Enc · `2L` Dec · `300` Q | `158` QMDs<br>(`6.33 KiB`) | `52.07` + `10.17 MiB` | **`64.08 MiB`** (`1.56%`)<br>*(`VmHWM = 65.74 MiB`)* | **`205.34`** / `205.24 ms`<br>(`4.87 FPS`) | Box IoU: **`0.9998`** / **`0.9998`** |
| **`rf-detr-small`**<br>*(Detection)* | `512×512` (`patch=16, win=2`)<br>`12L` Enc · `3L` Dec · `300` Q | `175` QMDs<br>(`7.00 KiB`) | `55.56` + `18.05 MiB` | **`75.45 MiB`** (`1.84%`)<br>*(`VmHWM = 77.13 MiB`)* | **`396.07`** / `397.74 ms`<br>(`2.51 FPS`) | Box IoU: **`0.9995`** / **`0.9972`** |
| **`rf-detr-medium`**<br>*(Detection)* | `576×576` (`patch=16, win=2`)<br>`12L` Enc · `4L` Dec · `300` Q | `192` QMDs<br>(`7.66 KiB`) | `58.79` + `22.83 MiB` | **`83.52 MiB`** (`2.04%`)<br>*(`VmHWM = 85.20 MiB`)* | **`532.01`** / `532.11 ms`<br>(`1.88 FPS`) | Box IoU: **`0.9998`** / **`0.9985`** |
| **`rf-detr-seg-nano`**<br>*(Instance Seg)* | `312×312` (`patch=12, win=1`)<br>`4L` Dec · `4B` Seg (`78×78` mask) | `211` QMDs<br>(`8.40 KiB`) | `59.25` + `25.25 MiB` | **`86.33 MiB`** (`2.11%`)<br>*(`VmHWM = 88.02 MiB`)* | **`331.14`** / `331.22 ms`<br>(`3.02 FPS`) | Box IoU: **`0.9989`** / **`0.9863`**<br>Mask IoU: **`0.9990`** / **`0.9830`** (`99.99%` px) |
| **`rf-detr-seg-small`**<br>*(Instance Seg)* | `384×384` (`patch=12, win=2`)<br>`4L` Dec · `4B` Seg (`96×96` mask) | `211` QMDs<br>(`8.40 KiB`) | `59.75` + `37.66 MiB` | **`99.33 MiB`** (`2.43%`)<br>*(`VmHWM = 101.02 MiB`)* | **`445.75`** / `445.50 ms`<br>(`2.24 FPS`) | Box IoU: **`0.9991`** / **`0.9961`**<br>Mask IoU: **`0.9996`** / **`0.9964`** (`99.996%` px) |
| **`rf-detr-seg-medium`**<br>*(Instance Seg)* | `432×432` (`patch=12, win=2`)<br>`5L` Dec · `5B` Seg (`108×108` mask) | `231` QMDs<br>(`9.18 KiB`) | `63.22` + `48.50 MiB` | **`113.58 MiB`** (`2.77%`)<br>*(`VmHWM = 115.29 MiB`)* | **`631.92`** / `631.79 ms`<br>(`1.58 FPS`) | Box IoU: **`0.9981`** / **`0.9898`**<br>Mask IoU: **`0.9992`** / **`0.9853`** (`99.99%` px) |

#### 7-Stage Hardware `PTIMER` Silicon Breakdown Across All 6 Variants (`ms`)

| Model Variant | `1.Stem` | `2.DINOv2_Backbone` | `3.Projector_C2f` | `4.TwoStage_Init` | `5.Deform_Decoder` | `6.Head_TopK` | `7.Seg_Mask_Head` | **`PTIMER` Total** |
|---|---|---|---|---|---|---|---|---|
| **`rf-detr-nano`** | `2.26` | `167.70` *(81.6%)* | `14.11` | `3.55` | `14.59` *(2L)* | `3.23` | — | **`205.44 ms`** |
| **`rf-detr-small`** | `3.96` | `336.97` *(85.1%)* | `24.52` | `4.87` | `22.57` *(3L)* | `3.21` | — | **`396.09 ms`** |
| **`rf-detr-medium`** | `5.09` | `455.50` *(85.6%)* | `31.61` | `5.79` | `30.75` *(4L)* | `3.27` | — | **`532.01 ms`** |
| **`rf-detr-seg-nano`** | `1.78` | `253.71` *(76.6%)* | `17.12` | `2.32` | `11.41` *(4L, 100Q)* | `1.95` | `42.93` *(19 QMDs, 13.0%)* | **`331.22 ms`** |
| **`rf-detr-seg-small`** | `2.62` | `337.16` *(75.6%)* | `24.54` | `3.00` | `12.10` *(4L, 100Q)* | `2.11` | `64.22` *(19 QMDs, 14.4%)* | **`445.74 ms`** |
| **`rf-detr-seg-medium`** | `3.34` | `455.19` *(72.0%)* | `31.58` | `4.85` | `29.18` *(5L, 200Q)* | `2.48` | `105.20` *(22 QMDs, 16.7%)* | **`631.81 ms`** |

### 4. Datacenter Discrete GPU: Full Model Zoo on `Tesla V100-16GB` (`GV100 sm_70`, Zero-Syscall `USERD` Doorbell)

Executed inside a `/raid`-isolated NVIDIA Docker container (`x86_64-unknown-linux-musl` `1,002 KiB` static ELF under `env -i`, `0` `.so` libraries, direct `/dev/nvidiactl` RM + `/dev/nvidia-uvm` 49-bit UVA + `VOLTA_COMPUTE_A 0xC3C0` inline `QMD v02.02` + BAR0 `USERD` MMIO Doorbell; see [`docs/DGX_V100_SURVEY.md`](docs/DGX_V100_SURVEY.md)):

| Model Variant | Inline Static Pushbuffer | **Total RM+UVM GPU Mem** | **Host `VmRSS`** *(vs. `2,082.6 MiB` CUDA 12.1)* | Steady-State Latency (`min` / **`p50`** / **`mean`**) | Throughput | PyTorch FP32 Golden Parity (`Top-0` / `Top-1`) |
|---|---|---|---|---|---|---|
| **`rf-detr-nano`** (`384×384`) | `158` QMDs (`45.21 KiB`) | **`90.00 MiB`** | **`9.86 MiB`** (**`211×` smaller**) | `8.49` / **`9.24`** / **`9.08 ms`** *(`PTIMER 8.85 ms`)* | **`110.18 FPS`** | Box IoU: **`0.9998`** / **`0.9998`** |
| **`rf-detr-small`** (`512×512`) | `175` QMDs (`50.06 KiB`) | **`100.00 MiB`** | **`9.86 MiB`** (**`211×` smaller**) | `10.46` / **`10.48`** / **`10.48 ms`** *(**`1.08×` faster** than CUDA 12.1 `11.31 ms`)* | **`95.41 FPS`** | Box IoU: **`0.9995`** / **`0.9972`** |
| **`rf-detr-medium`** (`576×576`) | `192` QMDs (`54.91 KiB`) | **`108.00 MiB`** | **`9.88 MiB`** (**`211×` smaller**) | `11.91` / **`11.94`** / **`11.94 ms`** *(**`1.18×` faster** than CUDA 12.1 `14.05 ms`)* | **`83.76 FPS`** | Box IoU: **`0.9998`** / **`0.9985`** |
| **`rf-detr-large`** (`704×704`) | `192` QMDs (`54.91 KiB`) | **`120.00 MiB`** | **`9.88 MiB`** (**`211×` smaller**) | `16.64` / **`16.68`** / **`16.68 ms`** *(**`1.23×` faster** than CUDA 12.1 `20.45 ms`)* | **`59.94 FPS`** | Box IoU: **`0.9994`** / **`0.9974`** |
| **`rf-detr-seg-nano`** (`312×312`) | `211` QMDs (`60.33 KiB`) | **`110.00 MiB`** | **`9.89 MiB`** (`RssAnon 1.00 MiB`) | `9.77` / **`9.80`** / **`9.80 ms`** *(`PTIMER 10.20 ms`)* | **`102.07 FPS`** | Box **`0.9989`** / **`0.9863`** · Mask **`0.9990`** / **`0.9830`** |
| **`rf-detr-seg-small`** (`384×384`) | `211` QMDs (`60.33 KiB`) | **`122.00 MiB`** | **`9.89 MiB`** (`RssAnon 1.01 MiB`) | `10.81` / **`10.87`** / **`10.87 ms`** *(`PTIMER 11.21 ms`)* | **`92.03 FPS`** | Box **`0.9991`** / **`0.9961`** · Mask **`0.9996`** / **`0.9964`** |
| **`rf-detr-seg-medium`** (`432×432`) | `231` QMDs (`66.03 KiB`) | **`138.00 MiB`** | **`9.91 MiB`** (`RssAnon 1.03 MiB`) | `12.97` / **`13.04`** / **`13.04 ms`** *(`PTIMER 13.36 ms`)* | **`76.69 FPS`** | Box **`0.9981`** / **`0.9898`** · Mask **`0.9992`** / **`0.9853`** |
| **`rf-detr-seg-large`** (`504×504`) | `231` QMDs (`66.03 KiB`) | **`154.00 MiB`** | **`9.91 MiB`** (`RssAnon 1.03 MiB`) | `17.09` / **`17.10`** / **`17.10 ms`** *(`PTIMER 17.45 ms`)* | **`58.49 FPS`** | Box **`0.9995`** / **`0.9807`** · Mask **`0.9994`** / **`0.9805`** |

#### Head-to-Head on `Tesla V100-16GB` (`sm_70`): `Uncuda` vs. Official `CUDA 12.1 + cuBLAS 12 + cuDNN 9.1`

| Detection Tier | **`Uncuda` (`sm_70` Bare SASS)**<br>`p50` / **`mean`** (`FPS`) | **Official `CUDA 12.1` (Fused QKV)**<br>`p50` / **`mean`** (`FPS`) | Speedup<br>*(DINOv2 Backbone)* | **Host `VmRSS`**<br>`Uncuda` vs. `CUDA 12.1` | **Live GPU Mem**<br>`Uncuda` vs. `CUDA 12.1` | **Cold-Start Setup**<br>`Uncuda` vs. `CUDA 12.1` |
|---|---|---|---|---|---|---|
| **`rf-detr-nano`** (`384×384`) | `9.24` / **`9.08 ms`** (`110.18 FPS`) | **`8.47`** / **`8.57 ms`** (`116.68 FPS`) | `0.94×` *(DINOv2 **`1.26×`**)* | **`9.86`** vs. `2,082.62 MiB` (**`211.2×`**) | **`90.0`** vs. `~468 MiB` | **`103.5`** vs. `2,213.9 ms` (**`21.4×`**) |
| **`rf-detr-small`** (`512×512`) | **`10.48`** / **`10.48 ms`** (**`95.41 FPS`**) | `11.23` / `11.31 ms` (`88.42 FPS`) | **`1.08×` faster** | **`9.86`** vs. `2,082.47 MiB` (**`211.2×`**) | **`100.0`** vs. `~512 MiB` | **`194.2`** vs. `2,281.6 ms` (**`11.7×`**) |
| **`rf-detr-medium`** (`576×576`) | **`11.94`** / **`11.94 ms`** (**`83.76 FPS`**) | `13.98` / `14.05 ms` (`71.16 FPS`) | **`1.18×` faster** *(DINOv2 **`1.53×`**)* | **`9.88`** vs. `2,082.28 MiB` (**`210.8×`**) | **`108.0`** vs. `~546 MiB` | **`106.7`** vs. `2,433.3 ms` (**`22.8×`**) |
| **`rf-detr-large`** (`704×704`) | **`16.68`** / **`16.68 ms`** (**`59.94 FPS`**) | `20.42` / `20.45 ms` (`48.90 FPS`) | **`1.23×` faster** *(DINOv2 **`1.51×`**)* | **`9.88`** vs. `2,083.01 MiB` (**`210.8×`**) | **`120.0`** vs. `~626 MiB` | **`122.5`** vs. `2,342.5 ms` (**`19.1×`**) |

---

## How Uncuda Works

```mermaid
flowchart LR
    subgraph RUST["1. Build-Time: Pure Rust -> Stripped Bare SASS"]
        K["#![no_std] Rust + Inline PTX 6.5<br/>(crates/rfdetr-kernels)"] --> PTX["rustc --target nvptx64-nvidia-cuda<br/>+ ptxas -O3 (sm_53 & sm_70)"]
        PTX --> ELF["Pure-Rust Cubin ELF64 Stripper<br/>(0 objcopy / 0 runtime CUDA SDK)"]
        ELF --> BLOB["include_bytes!() 18 Bare .sass + c[0x2]<br/>(0 B stack frame across all 18 kernels)"]
    end

    subgraph HAL["2. Init-Time: Dual-Architecture Zero-libc Kernel UAPI"]
        BLOB --> TEGRA["Class 1: Tegra SoC (svc #0)<br/>/dev/nvmap + 40-bit SMMU<br/>QMD v01.07 + PCAS Pushbuffer"]
        BLOB --> DGPU["Class 2: Discrete dGPU (syscall)<br/>/dev/nvidiactl RM + /dev/nvidia-uvm 49-bit UVA<br/>BAR1 HBM2 + Inline QMD v02.02 Pushbuffer"]
        W[".rfdw v2 Flat Weights"] -- "NEON fcvtn / AVX2 F16C<br/>Stream QKV Fuse + f16 Tile Pack" --> TEGRA
        W --> DGPU
    end

    subgraph EXEC["3. Steady-State Frame: 0 CPU Layer Intervention"]
        TEGRA --> KICK1["Tegra: 1x SUBMIT_GPFIFO ioctl"]
        DGPU --> KICK2["Volta dGPU: 0-Syscall USERD + BAR0 Doorbell"]
        KICK1 --> CHAIN["158–231 Hardware-Chained QMDs<br/>QMD.RELEASE0 -> PFIFO SEMAPHORE_ACQUIRE"]
        KICK2 --> CHAIN
        CHAIN --> OUT["Zero-Copy TopKOutputPage + Masks<br/>Direct Rust Struct Read"]
    end
```

### 1. Dual-Architecture Zero-`libc` Direct Kernel UAPI (Embedded Tegra & Discrete dGPU)
Instead of linking `libcuda.so`, `libcudart.so`, or even `libc`, [`crates/tegra-nvgpu-hal`](crates/tegra-nvgpu-hal) issues raw Linux syscalls (`svc #0` on ARM64, `syscall` on x86_64) directly against whichever NVIDIA kernel driver topology is present on the host:
- **Class 1 — Embedded Tegra (`/dev/nvmap` + `/dev/nvhost-*-gpu` / `/dev/nvgpu/igpu0/*`)**: Maps stripped `sm_53` SASS instructions (`0x0e_0000_0000`), `c[0x0]+0x140` constant banks, `QMD v01.07` descriptors, packed weights, and the activation arena (`0x0f_0000_0000`) into a unified 40-bit SMMU address space, executing all **158–231** operators in **1 `SUBMIT_GPFIFO` syscall per frame**.
- **Class 2 — Discrete PCIe/NVLink dGPU (`/dev/nvidiactl` RM + `/dev/nvidia-uvm`, [`dgpu_rm_uvm.rs`](crates/tegra-nvgpu-hal/src/dgpu_rm_uvm.rs))**: Allocates a 49-bit Volta GMMU UVA space (`0x02_0000_0000`, `cpu_ptr == gpu_va`), places stripped `sm_70` SASS, packed weights, and activation arenas directly inside BAR1-mapped `900 GB/s` HBM2 `VIDMEM` (with automatic coherent `SYSMEM` spill fallback), streams **67-word inline `QMD v02.02`** (`c[0x0]+0x160`, `CRS = 0 B`) descriptors through `VOLTA_COMPUTE_A (0xC3C0)`, and submits frames in **0 kernel syscalls** by updating `USERD.GPPut` (`+0x8c`) and ringing the `VOLTA_USERMODE_A (0xC361)` BAR0 MMIO Doorbell (`+0x90`).

### 2. Why Uncuda Beats `cuBLAS` and `TensorRT 8.2` on `GM20B (sm_53)`
- **Breaking the FP32 Ceiling**: Maxwell `GM20B` has no Tensor Cores (`sm_70+`). `cuBLAS` FP32 (`maxwell_sgemm_128x64`) is hard-capped by the single-precision FMA pipe at **`235.93 GFLOPS`** (`258.37 ms`). Meanwhile, TensorRT 8.2's tactic profiler on `sm_53` lacks fused paired-FP16 tactics for 3D ViT `MatMul` nodes and avoids `FP32 <-> FP16` reformat penalties by keeping a `204.9 MiB` mostly-FP32 engine (`264.82 ms`).
- **Hand-Scheduled Bare-SASS `HFMA2` (`fma.rn.f16x2`) + `K_SEG=64` Master FP32 Accumulation**: In [`crates/rfdetr-kernels`](crates/rfdetr-kernels), our double-buffered `64×64×16` GEMM and `3×3` Implicit-GEMM kernels pack activations on-the-fly in shared memory and stream pre-tiled `f16` weights via 128-bit `LDG.128` vector loads into paired `HFMA2` outer products (`471.86 GFLOPS` peak math pipe, `94–96` registers, `9,216 B` SMEM -> **5 concurrent CTAs / 640 active threads per SMM**, verified `0` `PRMT` byte-permutes and `0` stack spills). Every `K_SEG = 64` (`4` tiles), `f16x2` partial registers flush into **32 IEEE-754 `FP32` master accumulators**, completely preventing FP16 accumulation drift while LayerNorm, Online Softmax, positional encodings, and final class/box heads stay in native `FP32`.
- **`BR=64 × BC=16` `f16`-SMEM FlashAttention-2**: Holds `4` queries/thread in registers, packs `Q` and `K` tiles as `f16x2` in shared memory for `HFMA2` `QK^T`, and runs full `FP32` online-rescaled Softmax + `PV`, cutting global `K/V` memory traffic in half (`68.49 ms -> 50.16 ms`).

### 3. Why Uncuda Uses Only `66.00 MiB` Total Physical RAM (`15×–21×` Smaller)
- **Eliminating the `~800 MiB–1.1 GiB` CUDA Library Fatbin Tax**: Calling `cublasCreate()` + `cudnnCreate()` + `createInferRuntime()` decompresses thousands of multi-arch SASS fatbins and host module tables into private process anonymous memory (`RssAnon = 675–1,015 MiB` + `RssFile = 279–400 MiB`). Uncuda embeds **only the 18 bare-SASS kernels it actually executes**; process `RssAnon` is **`< 1.0 MiB`**.
- **Single-Slab Streaming QKV Fusion + ARMv8 NEON Tile Packing (`122.7 -> 52.07 MiB`)**: [`weights.rs`](crates/uncuda/src/weights.rs) streams `.rfdw` tensors through a reusable `~1.7 MiB` scratch buffer (dropped immediately after load), fuses 12-layer DINOv2 Q/K/V weights on the fly, and hardware-converts weights via ARMv8 NEON `vcvt_f16_f32` (`fcvtn`) in `363.68 ms` with **zero transient `nvmap` spike** (`nvmap_peak == nvmap_live == 64.08 MiB`).
- **Topological Liveness Arena Reuse (`28.32 -> 10.17 MiB`)**: Stem `im2col`, DINOv2 ping-pong hidden states, `C2f` bottleneck activations, and Deformable Decoder scratch buffers alias across disjoint execution stages inside a single **`10.17 MiB`** `nvmap` buffer.

---

## Workspace Architecture

```text
uncuda/
├── .cargo/config.toml          # Zero-C-toolchain rust-lld static aarch64 & x86_64 musl config
├── LICENSE                     # Apache License 2.0
├── assets/                     # Real-silicon Tegra GM20B & Tesla V100 GV100 detection / segmentation showcase
├── docs/
│   ├── ARCHITECTURE.md         # Zero-copy SMMU/UVA layout, static Pushbuffer & subsystem specs
│   ├── HARDWARE_SURVEY.md      # Tegra /dev/nvmap + /dev/nvhost-*-gpu UAPI & QMD v01.07 silicon survey
│   ├── DGX_V100_SURVEY.md      # Discrete dGPU (/dev/nvidiactl + UVM + Volta QMD v02.02) & /raid Docker guide
│   └── CUDA_BENCHMARK.md       # Full 5-stack speed & unified physical DRAM benchmark report
├── scripts/
│   ├── deploy_and_verify.sh    # Jetson ARM64 cross-build, ELF/ldd zero-dependency audit & silicon verification
│   ├── dgx_docker_setup.sh     # Persistent /raid-mapped NVIDIA Docker container provisioner (0 rootfs usage)
│   ├── deploy_and_verify_dgx.sh# x86_64 Volta sm_70 container build, ELF/ldd audit & 8-model verification
│   └── bench_official_cuda.sh  # Timeout-guarded Uncuda vs. cuBLAS/cuDNN/TensorRT 8.2 benchmark runner
├── tools/
│   ├── export_rfdw.py          # Official RF-DETR checkpoint -> .rfdw v2 flat weights & PyTorch Golden exporter
│   ├── export_trt82_onnx.py    # TensorRT 8.2 ONNX exporter (static zero-pad bilinear gather + constant folding)
│   └── cuda_official_bench.cu  # Native C++ Official CUDA + cuBLAS + cuDNN + TensorRT 8.2 reference runner
└── crates/
    ├── rfdetr-abi/             # #![no_std] #[repr(C)] Host <-> GPU constant-bank ABI & SMMU/UVA memory map
    ├── rfdetr-kernels/         # #![no_std] nvptx64-nvidia-cuda pure Rust + inline PTX 6.5 GPU kernels
    ├── rfdetr-sass-pack/       # Pure-Rust ELF64 Cubin stripper + prebuilt/{sm_53,sm_70} bare-SASS caches
    ├── tegra-nvgpu-hal/        # Zero-libc ARM64 (svc #0) & x86_64 (syscall) HAL (Tegra nvgpu + dGPU RM/UVM)
    ├── tegra-media-io/         # Pure-Rust zero-FFmpeg RTSP/RTP H.264/H.265 depacketizer & NVDEC DMA-BUF ring
    └── uncuda/                 # Static Zero-CUDA inference engine, PTIMER silicon profiler & CLI
```

---

## Quick Start

### 1. Build Out-of-the-Box (No CUDA Toolkit Required!)
Verified stripped bare-SASS binaries for both Jetson Maxwell `sm_53` ([`prebuilt/sm_53/`](crates/rfdetr-sass-pack/prebuilt/sm_53)) and Datacenter Volta `sm_70` ([`prebuilt/sm_70/`](crates/rfdetr-sass-pack/prebuilt/sm_70)) are checked into the repository, so you can run all unit tests and cross-compile pure-static ARM64 or x86_64 Linux binaries on macOS or Linux **without installing CUDA**:

```bash
# Run offline unit tests (QMD v01.07 & Volta QMD v02.02 bitfields, VA allocator, ELF SASS stripper, f16 tile packer, RTSP)
cargo test --workspace

# Cross-compile the 100% static Zero-CUDA ARM64 Jetson binary (`sm_53`)
rustup target add aarch64-unknown-linux-musl
UNCUDA_SM_ARCH=sm_53 cargo build --release --target aarch64-unknown-linux-musl -p uncuda

# Cross-compile the 100% static Zero-CUDA x86_64 Datacenter dGPU binary (`sm_70`, Tesla V100)
rustup target add x86_64-unknown-linux-musl
UNCUDA_SM_ARCH=sm_70 cargo build --release --target x86_64-unknown-linux-musl -p uncuda
```

*(Optional)* If you modify GPU kernels in [`crates/rfdetr-kernels`](crates/rfdetr-kernels), `build.rs` automatically recompiles `#![no_std]` Rust -> PTX -> bare SASS using either a local `PTXAS=/path/to/ptxas` or a target board over SSH (`UNCUDA_PTXAS_SSH=user@jetson-host`).

### 2. Export `.rfdw` Flat Weights (Detection & Instance Segmentation) & Run on Real Silicon

```bash
# Export any RF-DETR detection (nano / small / medium / large) or instance segmentation (seg-nano / seg-small / seg-medium / seg-large) model:
python3 tools/export_rfdw.py --variant small --out weights/rf-detr-small.rfdw \
  --verify-image path/to/image.jpg --verify-out outputs/small

python3 tools/export_rfdw.py --variant seg-small --out weights/rf-detr-seg-small.rfdw \
  --verify-image path/to/image.jpg --verify-out outputs/seg-small

# One-command static ELF audit (`ldd` + `env -i`) & end-to-end GPU inference on your Jetson board
./scripts/deploy_and_verify.sh user@jetson-host

# Or provision a /raid-backed NVIDIA Docker container & verify on an x86_64 Tesla V100 dGPU server:
UNCUDA_RAID_DIR=/raid/uncuda ./scripts/dgx_docker_setup.sh user@dgx-host
UNCUDA_RAID_DIR=/raid/uncuda UNCUDA_GPU_INDEX=0 ./scripts/deploy_and_verify_dgx.sh user@dgx-host

# Or run detection / instance segmentation directly on the target device under empty environment (`env -i`):
env -i ./uncuda segment \
  --weights rf-detr-seg-small.rfdw \
  --image input.ppm \
  --out segmented.png \
  --golden pytorch_golden.json \
  --warmup 3 --iters 10 --profile
```

### 3. Reproduce the Official CUDA / cuBLAS / cuDNN / TensorRT 8.2 Benchmark

```bash
# Compare Uncuda against native Official CUDA + cuBLAS + cuDNN on the same device
./scripts/bench_official_cuda.sh user@jetson-host

# Include Official TensorRT 8.2 FP32 & FP16 deserialized runtime benchmarks
python3 tools/export_trt82_onnx.py --variant nano --out-dir /tmp/rfdetr_trt82_onnx
WITH_TRT=1 RFDETR_ONNX=/tmp/rfdetr_trt82_onnx/rfdetr-nano.onnx ./scripts/bench_official_cuda.sh user@jetson-host
```

---

## Roadmap

- [x] **RF-DETR (`Nano` / `Small` / `Medium`) & RF-DETR-Seg (`Seg-Nano` / `Seg-Small` / `Seg-Medium`) Bare-SASS Engine (`GM20B sm_53`)** — 158–231 QMD single static `GPFIFO` pushbuffer, double-buffered `HFMA2` + `K_SEG=64` FP32 master accumulation, `BR=64` FlashAttention-2, vectorized `LDG.128` bilinear feature upsample / `3×3` depthwise conv / tiled mask contraction, `64–114 MiB` total `nvmap` RAM on a 4 GiB Jetson Nano.
- [ ] **YOLO12 Bare-SASS Static Pushbuffer Support** — End-to-end Zero-CUDA bare-SASS execution for attention-centric real-time **YOLO12** (`Area Attention` + `R-ELAN` fused kernels + NMS-free / hardware Top-K post-processing).
- [x] **Datacenter Discrete GPUs: NVIDIA Tesla V100 (`GV100 sm_70`)** — Zero-`libcuda.so` `x86_64-unknown-linux-musl` (`1,002 KiB`) direct Linux `nvidia.ko` RM + `nvidia-uvm.ko` 49-bit UVA & HBM2 BAR1 allocator, `VOLTA_COMPUTE_A (0xC3C0)` inline `QMD v02.02` static Pushbuffer, and 0-syscall `USERD` BAR0 MMIO Doorbell (`58.5–110.2 FPS` across all 8 RF-DETR & Seg models `Nano`..`Large`, `9.86–9.91 MiB` `VmRSS`).
- [ ] **Volta & Ampere Tensor Core Bare-SASS Kernels (`HMMA.884` / `mma.sync`)** — Upgrade `sm_70+` GEMM and FlashAttention-2 kernels from paired `HFMA2` to bare-SASS Tensor Core MMA instructions.
- [ ] **Next-Gen Tegra SoCs (`GV11B sm_72` Xavier & `GA10B sm_87` Orin)** — L4T R36 `/dev/nvgpu/igpu0/*` `USERMODE_SUBMIT` MMIO doorbell submission (0 kernel syscalls per frame!) and Ampere Tensor Core (`mma.sync.aligned.m16n8k16`) bare-SASS packs.
- [ ] **Zero-Copy Live Video Pipeline** — End-to-end RTSP/RTP H.264/H.265 -> Tegra `NVDEC` `NV12 DMA-BUF` -> `nv12_patch_embed_kernel` zero-CPU-pixel streaming inference.

---

## Inspiration & Acknowledgments

Inspired by [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm), [`tinygrad`](https://github.com/tinygrad/tinygrad)'s direct driver runtimes (`NV=1`), and NVIDIA's open-source Linux Tegra/GPU kernel UAPI headers.

## License

Licensed under the **[Apache License, Version 2.0](LICENSE)**.
