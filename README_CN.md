<div align="center">

# Uncuda

### **Un-CUDA your GPU.**

**100% 纯 Rust · 裸 SASS 硬件机器码 · Linux 内核 `ioctl` / `GPFIFO` / `QMD` 硬件直驱**  
*零 `libcuda.so` · 零 `cuBLAS` · 零 `cuDNN` · 零 `TensorRT` · 零动态 `libc`*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Language: 100% Rust](https://img.shields.io/badge/Rust-100%25_%23!%5Bno__std%5D_%2B_musl-orange.svg)](Cargo.toml)
[![CUDA Runtime: 0 Bytes](https://img.shields.io/badge/Userspace_CUDA-0_Bytes-brightgreen.svg)](#实机五栈硬核对比uncuda-vs-官方-nvidia-cuda--tensorrt)
[![Binary Size: 793 KiB](https://img.shields.io/badge/Static_ELF-793_KiB-blueviolet.svg)](#快速上手)

**[English](README.md)** | **简体中文**

</div>

---

如果彻底剥离高达 **1.2 GB** 的用户态 NVIDIA CUDA Runtime、`cuBLAS`、`cuDNN`、`TensorRT` 乃至 C 标准库 `libc`——仅凭单个 **`793 KiB`** 的 100% 纯 Rust 静态二进制文件，通过原生 ARM64 `svc #0` 系统调用直驱 `/dev/nvmap` 与 `/dev/nvgpu` 内核 `ioctl`、手写 `QMD` 硬件启动描述符、单条静态 `GPFIFO` Pushbuffer 与剥离 ELF 外壳的裸 **SASS** 机器码直接驾驭 GPU，会发生什么？

**实机测速证明：它不仅跑通了完整的端到端 Transformer 目标检测大模型（RF-DETR），而且单帧速度比 NVIDIA 官方 `cuBLAS + cuDNN` 和 `TensorRT 8.2` 快 `1.26× ~ 1.29×`（`205.10 ms` vs `258.37 ~ 264.82 ms`），冷启动仅 `0.71 s`，检测框与官方 PyTorch FP32 对齐 `IoU > 0.9997`，端到端总物理内存更是直降 `15× ~ 21×`（仅占 `66.00 MiB`，对比官方栈 `1,006 ~ 1,379 MiB`）！**

<div align="center">
  <img src="assets/rfdetr_gm20b_detected.jpg" alt="Uncuda 零 CUDA RF-DETR 实机检测效果图 (GM20B)" width="640" />
  <p><em>NVIDIA GM20B (<code>sm_53</code>) 真机在 <code>env -i ./uncuda detect</code> 零动态库环境下实测产出的检测结果（<code>PERSON 95.1%</code> IoU=0.999772，<code>SKIS 80.8%</code> IoU=0.999777，对齐官方 PyTorch FP32 Golden）。</em></p>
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

## 实机五栈硬核对比：Uncuda vs. 官方 NVIDIA CUDA & TensorRT

所有测试均在同一台 **NVIDIA Jetson Nano Developer Kit**（`Tegra X1 GM20B sm_53`，128 CUDA Cores @ 921.6 MHz，`4 GiB` 共享统一物理内存 LPDDR4，L4T R32.7.2 / JetPack 4.6.2，`MAXN` 模式）上，以顺序串行独占 GPU 方式对同一 **`RF-DETR Nano` (`384×384`)** 模型与 `640×425` 测试图像完成端到端实测（`warmup=3, iters=10`）。

### 1. 单帧稳态速度、冷启动与端到端统一物理内存对比表

| 推理引擎 / 软件栈 | 交付体积与运行时依赖 | 单帧稳态耗时 (`10` 次)<br>`min` / **`p50`** / **`mean`** / `max` | 稳态吞吐 | **端到端总统一物理内存**<br>*(`sys_mem_delta` / `VmHWM`)* | 冷启动总耗时<br>*(初始化 + 首帧)* | `Top-0` / `Top-1`<br>PyTorch `IoU` |
|---|---|---|---|---|---|---|
| **`Uncuda` (`v0.1`, 裸 SASS `HFMA2`)**<br>*158 QMD 单条静态 GPFIFO Pushbuffer* | **`793 KiB`** 纯静态 musl ELF<br>（**`0`** 动态库依赖） | `204.80` / **`205.13`** / **`205.10`** / `205.35 ms` | **`4.88 FPS`**<br>*(全场最快)* | **`66.00 MiB`** (**`1.0×`**)<br>*(仅占整板 4 GiB 的 **1.67%**)* | **`0.71 s`**<br>*(`0.41s` + `0.30s`)* | **`0.999772`**<br>**`0.999777`** |
| **Official CUDA 10.2 + cuBLAS + cuDNN**<br>*(原生 C++/CUDA，融合 QKV)* | `258 KiB` ELF + **`>750 MiB`**<br>`libcudart` / `libcublas` / `libcudnn` | `257.69` / **`258.52`** / **`258.37`** / `259.17 ms` | `3.87 FPS` | **`1,005.98 MiB`** (**`15.2×`**)<br>*(`VmHWM=1,011.47 MiB`)* | `4.14 s`<br>*(`2.58s` + `1.56s`)* | `0.999993`<br>`0.999999` |
| **Official CUDA 10.2 + cuBLAS + cuDNN**<br>*(原生 C++/CUDA，标准 3×Q/K/V)* | `258 KiB` ELF + **`>750 MiB`**<br>`libcudart` / `libcublas` / `libcudnn` | `258.21` / **`258.77`** / **`258.69`** / `259.45 ms` | `3.87 FPS` | **`971.14 MiB`** (**`14.7×`**)<br>*(`VmHWM=998.96 MiB`)* | `4.17 s`<br>*(`2.56s` + `1.61s`)* | `0.999993`<br>`0.999999` |
| **Official TensorRT 8.2.1.9 (FP32)**<br>*(`libnvinfer8` 独立反序列化部署进程)* | **`>1.2 GiB`** 动态库 +<br>**`206.89 MiB`** `.engine` | `261.08` / **`262.71`** / **`262.66`** / `264.21 ms` | `3.81 FPS` | **`1,379.39 MiB`** (**`20.9×`**)<br>*(编译期峰值 `1,991.35 MiB`)* | `6.70 s` 缓存加载<br>*(编译 `121.8 s`)* | `0.999993`<br>`0.999998` |
| **Official TensorRT 8.2.1.9 (FP16)**<br>*(`BuilderFlag::kFP16` 独立部署进程)* | **`>1.2 GiB`** 动态库 +<br>**`204.91 MiB`** `.engine` | `261.07` / **`264.67`** / **`264.82`** / `267.46 ms` | `3.78 FPS` | **`1,061.14 MiB`** (**`16.1×`**)<br>*(编译期峰值 `1,966.20 MiB`)* | `5.14 s` 缓存加载<br>*(编译 `239.6 s`)* | `0.999824`<br>`0.998604` |

> 完整分阶段硬件 `PTIMER` 硅片剖析、统一内存分项核算及 2,400 行原生 C++ 官方 CUDA/TensorRT 对照基准源码详见 [`docs/CUDA_BENCHMARK.md`](docs/CUDA_BENCHMARK.md) 与 [`tools/cuda_official_bench.cu`](tools/cuda_official_bench.cu)。

---

## 核心架构与反超原理

```mermaid
flowchart LR
    subgraph RUST["1. 构建期：纯 Rust -> 剥离裸 SASS"]
        K["#![no_std] Rust + 内联 PTX 6.5<br/>(crates/rfdetr-kernels)"] --> PTX["rustc --target nvptx64-nvidia-cuda<br/>+ ptxas -O3"]
        PTX --> ELF["纯 Rust Cubin ELF 剥离器<br/>(运行期 0 CUDA SDK 依赖)"]
        ELF --> BLOB["include_bytes!() 裸 .sass + c[0x2]<br/>(全网 15 个核总计 < 96 KiB)"]
    end

    subgraph HAL["2. 启动期：零 libc 内核直通 (svc #0)"]
        BLOB --> NVMAP["/dev/nvmap 统一物理内存<br/>(总计 64.08 MiB：权重 + Arena + QMD)"]
        W[".rfdw 扁平权重"] -- "NEON fcvtn 流式融合打包<br/>102.4 -> 52.1 MiB" --> NVMAP
        NVMAP --> SMMU["/dev/nvhost-as-gpu 40-bit SMMU<br/>代码段 0x0e_0000_0000 | 数据段 0x0f_0000_0000"]
        SMMU --> PB["158 个静态 QMD v01.07 描述符<br/>+ 单条链式 GPFIFO Pushbuffer (6.33 KiB)"]
    end

    subgraph EXEC["3. 稳态单帧：1 次 ioctl，CPU 零介入"]
        IMG["统一内存 RGB / NV12 图像"] --> KICK["单次 SUBMIT_GPFIFO ioctl"]
        KICK --> CHAIN["QMD #0 -> 硬件 RELEASE0 -> PFIFO ACQUIRE -> ... -> QMD #157"]
        CHAIN --> OUT["零拷贝 TopKOutputPage<br/>Rust 宿主直读检测框"]
    end
```

1. **零 `libc` 原生 ARM64 `svc #0` 内核直通 & 单条静态 `GPFIFO` Pushbuffer**：
   - [`crates/tegra-nvgpu-hal`](crates/tegra-nvgpu-hal) 不链接任何用户态 C 库或 `libcuda.so`，直接通过 ARM64 内联汇编 `svc #0` 操控 `/dev/nvmap` 与 `/dev/nvhost-*-gpu`（自动兼容 L4T R36 `/dev/nvgpu/igpu0/*`）。
   - 全网 **158 个算子**在初始化期一次性固化为 `6.33 KiB` 静态命令流；层间依赖通过 GPU 硬件 `QMD RELEASE0` 信号量写回 + 前端命令处理器 `PFIFO SEMAPHORE_ACQUIRE` 在硅片内部闭环衔接——**单帧仅需 1 次 `SUBMIT_GPFIFO` 系统调用，全程 CPU 零调度介入**。
2. **手写裸 SASS 双缓冲 `HFMA2` (`fma.rn.f16x2`) + `K_SEG=64` 分段主 FP32 累加器**：
   - `GM20B (sm_53)` 无 Tensor Core，`cuBLAS` FP32 SGEMM 卡在 `235.9 GFLOPS` 物理上限（`258.37 ms`），而 TensorRT 8.2 在 `sm_53` 上对 ViT 三维 `MatMul` 几乎全回退至 FP32（`264.82 ms`）。
   - [`crates/rfdetr-kernels`](crates/rfdetr-kernels) 中的 `64×64×16` 双缓冲 `HFMA2` 核函数通过 `LDG.128` 向量化加载预排 `f16` 权重 Tile，激活 `GM20B` `471.86 GFLOPS` 双倍配对半精度算力（每 SMM **5 个并发 CTA / 640 线程**，`0` `PRMT` 重排、`0` 栈溢出），并每 4 个 Tile（`K_SEG=64`）冲刷累加至 **32 个 IEEE-754 主 `FP32` 寄存器**，配合全精度 `FP32` LayerNorm / Online Softmax / 检测头，实现速度反超与 `IoU > 0.9997` 精度兼得。
3. **`66.00 MiB` 极致物理内存控制**：
   - 彻底省去 `cuBLAS` / `cuDNN` / `TensorRT` 初始化时解压至进程匿名内存的 `~800 MiB ~ 1.1 GiB` 预编译 Fatbin 算子表（Uncuda 进程 `RssAnon` 仅 **`0.94 MiB`**）；
   - 流式单 Slab QKV 融合与 ARMv8 NEON `vcvt_f16_f32` 打包将常驻权重压至 `52.07 MiB`（零瞬时显存峰值），跨阶段拓扑生命周期复用将激活 Arena 由 `28.32 MiB` 压至 **`10.17 MiB`**。

详细技术文档：
- [系统架构与 SMMU 地址布局规范 (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [Tegra 内核 UAPI 与 QMD v01.07 真机硬件调研 (`docs/HARDWARE_SURVEY.md`)](docs/HARDWARE_SURVEY.md)
- [Uncuda vs. 官方 CUDA / cuBLAS / cuDNN / TensorRT 8.2 实机评测报告 (`docs/CUDA_BENCHMARK.md`)](docs/CUDA_BENCHMARK.md)

---

## 快速上手

```bash
# 1. 开箱即用离线单测与交叉编译（仓库已内置校验过的 sm_53 裸 SASS 缓存，开发机无需安装 CUDA！）
cargo test --workspace
rustup target add aarch64-unknown-linux-musl
cargo build --release --target aarch64-unknown-linux-musl -p uncuda

# 2. 导出官方 RF-DETR 扁平权重 (.rfdw v2) 与 PyTorch FP32 Golden 校验包
python3 tools/export_rfdw.py --variant nano --out weights/rf-detr-nano.rfdw \
  --verify-image path/to/image.jpg --verify-out outputs

# 3. 一键推送至目标设备并在 env -i 零环境变量/零动态库下完成硬件验证
./scripts/deploy_and_verify.sh user@jetson-host

# 4. 复现 Uncuda vs 官方 CUDA 10.2 + cuBLAS + cuDNN (+ TensorRT 8.2) 五栈对比评测
./scripts/bench_official_cuda.sh user@jetson-host
```

---

## Roadmap（演进路线图）

- [x] **RF-DETR (`rf-detr-nano`) 零 CUDA 裸 SASS 静态图引擎 (`GM20B sm_53`)** — 158-QMD 单次 `GPFIFO` 提交、双缓冲 `HFMA2` + `K_SEG=64` FP32 主累加、`BR=64` FlashAttention-2，实机 `205.10 ms` / `66.00 MiB` 全面击败官方 `cuBLAS` 与 `TensorRT 8.2`。
- [ ] **YOLO12 模型支持** — 支持新一代注意力架构实时检测器 **YOLO12**（`Area Attention` + `R-ELAN` 裸 SASS 融合核函数与单条静态 Pushbuffer 端到端推理）。
- [ ] **数据中心独立显卡支持：NVIDIA Tesla V100 (`GV100 sm_70`)** — 打通 PCIe dGPU Linux `nvidia.ko` / `nvidia-uvm` Resource Manager (`RM`) `ioctl` 通道直驱、HBM2 显存页表管理、`QMD v02` 描述符及 Volta Tensor Core (`HMMA.884`) 裸 SASS 矩阵加速。
- [ ] **新一代 Jetson 架构扩展 (`GV11B sm_72` Xavier & `GA10B sm_87` Orin)** — 支持 L4T R36 `/dev/nvgpu/igpu0/*` `USERMODE_SUBMIT` 用户态 MMIO 门铃直写（稳态每帧 **0 系统调用**）与 Ampere Tensor Core `mma.sync` 裸 SASS 算子包。
- [ ] **零拷贝实时视频流管线** — 打通 RTSP/RTP H.264/H.265 -> Tegra `NVDEC` `NV12 DMA-BUF` -> `nv12_patch_embed_kernel` 全链路零 CPU 像素接触流式推理。

---

## 开源许可

本项目采用 **[Apache License 2.0](LICENSE)** 开源许可证发布。
