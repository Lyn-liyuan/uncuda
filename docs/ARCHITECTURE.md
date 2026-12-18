# `Uncuda` (`uncuda`)：基于 `llm.asm` 范式的 100% 纯 Rust 零 CUDA 裸 SASS 推理引擎架构设计

## 1. 设计哲学：将 `llm.asm` “去中间层”范式引入边缘 Tegra 与数据中心独立显卡

传统 NVIDIA 视觉推理栈（PyTorch / ONNXRuntime / TensorRT + `libcuda.so` + `cuBLAS` / `cuDNN` + DeepStream / FFmpeg + `glibc`）动辄引入 `1.2 ~ 2.0 GB` 的运行时动态库、数百 MB 的进程匿名内存（Fatbin 解压税）以及每次算子发射的用户态驱动栈开销。

`Uncuda` (*Un-CUDA your GPU*) 借鉴 [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) 的极简裸金属思想，构建了同时打通 **嵌入式 Tegra 统一内存 SoC（`Jetson Nano GM20B sm_53`）** 与 **数据中心独立显卡（`Tesla V100 GV100 sm_70`）** 两大类 NVIDIA 硬件架构的 **100% 纯 Rust、运行期零 `libcuda.so`、零 TensorRT、零 FFmpeg、零动态 `libc`** 单文件静态视觉推理引擎（`864 KiB ~ 1.0 MiB`）：

- **双硬件宿主直驱层 (`aarch64-unknown-linux-musl` & `x86_64-unknown-linux-musl` 纯静态 ELF)**：
  - **嵌入式 Tegra 后端 (`nvmap.rs` + `nvgpu.rs`)**：使用 ARM64 内联汇编 `svc #0` 发起 Linux 原生系统调用，直接操控 `/dev/nvmap` 统一 LPDDR4 内存与 `/dev/nvhost-*-gpu`（自动兼容 L4T R36 `/dev/nvgpu/igpu0/*`），构建 40-bit SMMU 页表、`QMD v01.07` 与单条 `PCAS` 静态 Pushbuffer（每帧仅 **1 次** `SUBMIT_GPFIFO` 系统调用）。
  - **数据中心独立显卡后端 (`dgpu_rm_uvm.rs`)**：使用 x86_64 内联汇编 `syscall` 直驱 `/dev/nvidiactl` + `/dev/nvidia<N>` (`nvidia.ko` RM) 与 `/dev/nvidia-uvm` (`nvidia-uvm.ko`)，建立 49-bit Volta GMMU 统一虚拟地址空间（`cpu_ptr == gpu_va`）、BAR1 直映 `900 GB/s` HBM2 `VIDMEM`（含自动溢出至一致性 `SYSMEM` 回退保护）、`VOLTA_COMPUTE_A (0xC3C0)` **内联 `QMD v02.02`**，以及 **`USERD.GPPut` + `VOLTA_USERMODE_A (0xC361)` BAR0 MMIO 门铃直写（稳态每帧 0 次系统调用）**。
- **GPU 算子侧 (`#![no_std]` + `nvptx64-nvidia-cuda` + 内联 PTX -> 剥离裸 SASS)**：
  - 所有 RF-DETR 核心算子全部用 `#![no_std]` Rust 编写，关键指令通过 `core::arch::asm!` 内联 PTX 精确控制（`fma.rn.f32`、`ld.global.nc.f32`、Warp Shuffle `shfl.bfly.b32`、`rsqrt.approx.f32`，以及 `sm_75+`/`sm_87` Orin 下的 Tensor Core `mma.sync.aligned.m16n8k8`）。
  - `crates/rfdetr-sass-pack/build.rs` 在构建期自动调用 `rustc --target nvptx64-nvidia-cuda -O` 与 `ptxas -O3 -v`，并用纯 Rust ELF 解析器剥离 Cubin 外壳，仅保留裸硬件 SASS 字节流与硬件资源常量表 (`REG_COUNT`, `SMEM_BYTES`, `CBANK_PARAM_OFFSET`)，通过 `include_bytes!()` 静态编入单个 `< 1 MB` 的宿主二进制。

---

## 2. 全链路零拷贝数据流与系统架构图

```mermaid
flowchart LR
    subgraph NET["1. 纯 Rust 异步流媒体层 (tegra-media-io)"]
        RTSP["RTSP / RTP / TCP-UDP<br/>零 FFmpeg 状态机"] --> NALU["H.264 / H.265 Annex-B<br/>零拷贝 NAL 聚合"]
    end

    subgraph DEC["2. 内核硬解与统一物理内存 (/dev/nvhost-nvdec + /dev/nvmap)"]
        NALU --> NVDEC["Tegra NVDEC 硬件解码"]
        NVDEC --> DMABUF["NV12 视频帧驻留 DRAM<br/>(DMA-BUF fd 环形槽位)"]
    end

    subgraph SMMU["3. 40-bit GPU SMMU 统一虚拟地址空间 (tegra-nvgpu-hal)"]
        DMABUF -- "MAP_BUFFER_EX<br/>CPU 零像素搬运" --> GVA_FRAME["Frame Ring GPU VA<br/>0x0f_1000_0000"]
        SASS["include_bytes!() 裸 SASS"] -- "一次性映射" --> GVA_PROG["Program Region VA<br/>0x0e_0000_0000"]
        WEIGHTS["只读扁平权重 (.rfdw)"] -- "mmap -> nvmap" --> GVA_W["Weights GPU VA<br/>0x0f_2000_0000"]
        ARENA["静态特征图 Arena + QMD 池"] --> GVA_A["Arena & QMD VA<br/>0x0f_0000_0000"]
    end

    subgraph GPU["4. 单条静态 Pushbuffer 整网推理 (单帧 1 次 Kickoff)"]
        GVA_FRAME --> K1["QMD 1: NV12 双线性缩放<br/>归一化 + ViT Patch 投影"]
        K1 --> K2["QMD 2..N: DINOv2 Backbone<br/>LayerNorm + FlashAttn + GEMM"]
        K2 --> K3["QMD N+1..M: Shallow Decoder<br/>多尺度可变形双线性采样"]
        K3 --> K4["QMD Final: 无 NMS Top-K 解码<br/>+ RELEASE0 硬件完成信号量"]
    end

    subgraph OUT["5. 统一内存直读流式分发"]
        K4 -- "零拷贝共享物理页" --> HOST_READ["Rust 宿主直读 &[TopKDetection; K]<br/>JSONL / Webhook / 消息队列"]
    end
```

---

## 3. 四大核心子系统技术方案

### 3.1 异步拉流与内核级硬解零拷贝 (`crates/tegra-media-io`)
1. **纯 Rust RTSP 2.0 / RTP 拆包器**：
   - 无 FFmpeg / GStreamer / Live555 依赖，直接基于 Rust 状态机实现 `OPTIONS -> DESCRIBE (SDP 解析 SPS/PPS/VPS) -> SETUP (Interleaved TCP / UDP) -> PLAY`。
   - 支持 RFC 6184 (H.264 Single NALU / STAP-A / FU-A) 与 RFC 7798 (H.265 Single / AP / FU) 分片重组，直接在预分配环形缓冲内拼装 Annex-B 起始码 (`0x00 0x00 0x00 0x01`)。
2. **双后端 Tegra NVDEC `DMA-BUF` 零拷贝抽象**：
   - 定义统一硬件帧句柄 `Nv12DmaBufFrame { dmabuf_fd, nvmap_handle, width, height, y_offset, uv_offset, y_stride, uv_stride, pts_us }`。
   - 在 L4T R35/R36 (Xavier/Orin) 对接 `/dev/video*` V4L2 M2M Stateful Decoder (`V4L2_PIX_FMT_H264` -> `V4L2_PIX_FMT_NV12M`, `VIDIOC_EXPBUF` 导出 `DMA-BUF` fd)；在 L4T R32 (Nano T210) 对接 `/dev/nvmap` + `/dev/nvhost-nvdec` Host1x 通道分配并驻留 NV12 平面。
   - 视频帧解码后物理页始终留在 LPDDR4 DRAM，仅将 `dmabuf_fd` 交由 `NVGPU_AS_IOCTL_MAP_BUFFER_EX` 挂入 GPU SMMU 页表，**CPU 全程零像素接触**。

### 3.2 纯 Rust 离线裸 SASS 算子包与 Host/Device 共享 ABI (`rfdetr-abi` + `rfdetr-kernels` + `rfdetr-sass-pack`)
1. **零序列化参数契约 (`crates/rfdetr-abi`)**：
   - `#![no_std]` crate，同时被 `nvptx64-nvidia-cuda` 设备核函数 crate 与 `aarch64-unknown-linux-musl` 宿主 crate 引用。
   - 所有核函数签名统一为 `pub unsafe extern "ptx-kernel" fn xxx_kernel(params: XxxParams)`，其中 `XxxParams` 为 `#[repr(C, align(8))]` 结构体，指针字段采用显式 64-bit GPU VA (`u64`)，确保跨架构 `size_of` / `align_of` 100% 恒等，直接映射到 NVIDIA Constant Bank `c[0x0][0x140..]`。
2. **覆盖 RF-DETR 全链路的核心算子库 (`crates/rfdetr-kernels`)**：
   - `saxpy_fma_kernel`：最小闭环基准核函数（内联 PTX `fma.rn.f32` + `ld.global.nc.f32`）。
   - `nv12_patch_embed_kernel`：直接读取 NV12 `DMA-BUF` 的 Y 平面与交错 UV 平面，完成双线性缩放、BT.601 YUV->RGB 转换、ImageNet 均值方差归一化，以及 `P×P` Patch Linear Projection + Position Embedding 融合。
   - `dinov2_layernorm_kernel`：基于内联 PTX Warp Shuffle (`shfl.bfly.b32`) + 快速倒数平方根 (`rsqrt.approx.f32`) 的零共享内存低延迟 LayerNorm。
   - `dinov2_gemm_f32_kernel`：支持 Bias 与精确/近似 GELU 激活融合的矩阵乘算子（`sm_53` 使用内联 PTX FMA 流水线；`sm_75+`/`sm_87` 提供 `mma.sync` Tensor Core PTX 宏扩展路径）。
   - `dinov2_flash_attn_kernel`：Online-Softmax 分块缩放点积注意力核函数，避免显式物化 `N×N` 注意力矩阵，大幅压缩 4GB 边缘设备带宽消耗。
   - `ms_deform_attn_sampling_kernel`：RF-DETR 浅层 Decoder 的核心算子——根据 Query 预测的 2D 参考点与采样偏移，在多尺度特征金字塔上执行硬件友好型双线性插值与注意力加权聚合。
   - `topk_decode_postproc_kernel`：RF-DETR 无 NMS（端到端二分图匹配架构）尾层算子——对 Decoder Query Logits 计算 Sigmoid 置信度与 `[cx, cy, w, h]` 边界框解码，选出固定长度 `Top-K` 目标直接写入统一物理内存 `TopKOutputPage`，并原子更新帧序号。
   - `two_stage_topk_gather_kernel`：支持高达 `48×48 = 2304` 空间 Token 网格的并行两阶段 Proposal 打分与 32-lane Warp Argmax 锦标赛选取（覆盖 `Nano` / `Small` / `Medium` / `Base` 及 `Seg` 全系列分辨率）。
   - `bilinear_upsample_nhwc_kernel` / `depthwise_conv3x3_nhwc_kernel` / `seg_mask_logits_kernel`：`RF-DETR-Seg` 实例分割头（Stage 7）专属 `LDG.128`/`STG.128` 向量化 NHWC 双线性特征上采样、`[3, 3, C]` 128-bit 合并访存 Depthwise `3×3` ConvNeXt 块及 `64×64` 共享内存分块 Query-Spatial 掩码张量收缩核函数，配合跨分支 Arena 内存复用在同一条静态 Pushbuffer 内一次性产出全图实例分割掩码 Logits。
3. **纯 Rust 裸 SASS 剥离器 (`crates/rfdetr-sass-pack/build.rs`)**：
   - 自动驱动 `rustc --target nvptx64-nvidia-cuda -O` -> `ptxas -O3 -v` -> 纯 Rust ELF64 Cubin 解析器：
     - 解析 `.nv.info` 中的 `EIATTR_REGCOUNT`、`SHT_PROGBITS` `.nv.shared.<kernel>` 大小、`.nv.info.<kernel>` 中的 `EIATTR_PARAM_CBANK` / `EIATTR_CBANK_PARAM_SIZE`；
     - 精确剥离 `.text.<kernel>` 裸机器码字节流落盘为 `.sass` 并计算 SHA-256 指纹，生成强类型 `KernelSpec` 常量表通过 `include_bytes!()` 内嵌至宿主。

### 3.3 双架构硬件直通运行时 (`crates/tegra-nvgpu-hal`：Tegra `nvmap/nvgpu` + dGPU `RM/UVM`)
1. **零 `libc` 双架构原生 Syscall 层 (`syscall.rs`)**：
   - 在 `aarch64` 下使用 `svc #0`、在 `x86_64` 下使用 `syscall` + `mfence` 直接封装 Linux 内核系统调用（`openat`, `close`, `ioctl`, `mmap`, `munmap`, `ppoll`, `nanosleep`, `clock_gettime`），运行时自动探测当前内核暴露的 GPU 设备拓扑（`DeviceNodeTopology`）。
2. **嵌入式 Tegra 40-bit SMMU 统一内存后端 (`nvmap.rs` + `nvgpu.rs`)**：
   - `NvMapClient`：创建物理页句柄、支持 `InnerCacheable` / `WriteCombine` 策略、导出/导入 `DMA-BUF` fd、CPU 零拷贝 `mmap`。
   - `TegraGpuContext`：自动探测 L4T R32 (`/dev/nvhost-*-gpu`) 与 L4T R35/R36 (`/dev/nvgpu/igpu0/*`) 节点拓扑；创建 40-bit SMMU `AddressSpace`，预留固定虚拟地址分区：
     - `0x01_0000_0000`: Host FIFO / Pushbuffer / 信号量控制区
     - `0x0e_0000_0000`: Bare SASS 机器码只读区 (`SET_PROGRAM_REGION`)
     - `0x0f_0000_0000`: Constant Bank `c[0x0]`、QMD 描述符表、权重 mmap 区、静态特征图 Arena、NV12 `DMA-BUF` 输入槽位与 Top-K 统一内存输出页
3. **独立显卡 RM + UVM 49-bit UVA & BAR0 `USERD` 门铃后端 (`dgpu_rm_uvm.rs`)**：
   - 通过 `NV_ESC_RM_ALLOC` / `NV_ESC_RM_VID_HEAP_CONTROL (0x4a)` / `UVM_CREATE_EXTERNAL_RANGE (73)` / `UVM_MAP_EXTERNAL_ALLOCATION (33)` 在 `0x02_0000_0000` 分配 `2 GiB` 40-bit 兼容统一虚拟地址池（CPU 与 GPU 同址直映），优先将裸 SASS、打包权重与激活 Arena 放入 BAR1 映射的 `900 GB/s` HBM2 `VIDMEM`（超预算或 BAR1 碎片化时自动无缝回退至 PCIe 一致性 `SYSMEM`）。
   - 建立 `KEPLER_CHANNEL_GROUP_A (0xA06C)` + `VOLTA_CHANNEL_GPFIFO_A (0xC36F)` + `VOLTA_COMPUTE_A (0xC3C0)`（`128 MiB` `UVM_REGISTER_CHANNEL` 上下文窗口，全套 18 个零栈叶核函数 `CRS = 0 B`），稳态帧通过 BAR1 同步读冲刷 WC 缓冲 + `USERD.GPPut` (`+0x8c`) + `VOLTA_USERMODE_A (0xC361)` BAR0 MMIO Doorbell (`+0x90`) 实现 **每帧 0 系统调用提交**。
4. **静态图固化：单条 Pushbuffer + 硬件信号量链 (`qmd.rs` + `pushbuffer.rs`)**：
   - 初始化阶段一次性构建 RF-DETR 全网所有层的 `c[0x0]`（`sm_53` `+0x140` / `sm_70` `+0x160`）常量块与 256B 对齐 `QMD v01.07` 或内联 `QMD v02.02` 描述符。
   - 将全网 `158 ~ 231` 个算子及层间硬件 `QMD.RELEASE0 -> PFIFO SEMAPHORE_ACQUIRE` 屏障固化进 **单条静态 Pushbuffer**，稳态推理全程 **CPU 零层间介入**！

### 3.4 只读扁平权重与静态特征图 Arena (`crates/uncuda`)
- **`.rfdw` (RF-DETR Flat Weights v2) 零解析格式**：64B Magic Header + 256B 对齐原始张量段，流式单 Slab 读取期即时执行 DINOv2 12 层 QKV 权重融合与硬件半精度向量打包（ARM64 NEON `vcvt_f16_f32` / x86_64 AVX2+`F16C` `vcvtps2ph`），全程峰值等于常驻，零瞬时显存膨胀。
- **静态生命周期 Arena 规划器 (`ArenaOffsets`)**：在引擎启动期按拓扑生命周期复用 Stem、DINOv2 Ping-Pong 激活、Projector `C2f` 瓶颈特征、Deformable Decoder 工作区与 Stage-7 分割头特征缓冲，运行期 `malloc/free` 次数严格为 **0**。

### 3.5 全系列 8 档多尺度检测与 Stage-7 实例分割静态图扩展 (`Nano` ~ `Large` & `Seg-Nano` ~ `Seg-Large`)
- **统一静态图编译器**：`RfDetrCompiledEngine::compile` 根据 `.rfdw` Header 自动适配全系列 8 档模型分辨率（检测 `384 / 512 / 576 / 704`，分割 `312 / 384 / 432 / 504`）、Patch 粒度（`12` / `16`）、Window 划分（`1×1` 全局或 `2×2` 窗口/全局交替）、Decoder 层数（`2L` ~ `5L`）、Query 数（`100` ~ `300`）与可选的 Stage-7 `SegmentationHead`（`4B` / `5B` ConvNeXt Depthwise 交互块，掩码分辨率 `78×78` ~ `126×126`），一次性生成 `158 ~ 231` 个链式 QMD 描述符并固化进单条静态 `GPFIFO` Pushbuffer。
- **亚像素对齐全分辨率掩码解码与渲染**：宿主侧仅对置信度过阈值的 `Top-K` 实例从统一内存读取 `[H_m, W_m]` 掩码 Logits，按与官方 `F.interpolate(..., mode="bilinear", align_corners=False)` 完全一致的坐标映射双线性上采样至原图分辨率，对齐 PyTorch FP32 Golden `MaskIoU > 0.999`（像素一致率高达 `99.996%`），并直接渲染半透明彩色实例掩码与 1px 高亮轮廓。

---

## 4. 跨代 Jetson 与数据中心 dGPU 硬件兼容矩阵

| 特性 | Jetson Nano (`T210`, 实测基准平台) | 数据中心 Tesla V100 (`GV100`, `x86_64` dGPU) | Jetson Xavier NX / AGX (`T194`) | Jetson Orin Nano / NX / AGX (`T234`) |
|---|---|---|---|---|
| **GPU 架构 / SM** | Maxwell `GM20B` (`sm_53`) | Volta `GV100` (`sm_70`) | Volta `GV11B` (`sm_72`) | Ampere `GA10B` (`sm_87`) |
| **宿主 Target** | `aarch64-unknown-linux-musl` (`svc #0` + NEON) | `x86_64-unknown-linux-musl` (`syscall` + AVX2/`F16C`) | `aarch64-unknown-linux-musl` | `aarch64-unknown-linux-musl` |
| **Compute / GPFIFO Class** | `0xB1C0` / `0xB06F` | `0xC3C0` / `0xC36F` (`+ 0xC361` Usermode) | `0xC3C0` / `0xC36F` | `0xC7C0` / `0xC56F` |
| **QMD 版本与 `c[0x0]` 偏移** | QMD v01.07 (`+0x140`, PCAS 发射) | **Inline QMD v02.02** (`+0x160`, `0x0318` 内联发射) | QMD v02.02 (`+0x160`) | QMD v03.00 (`+0x160`) |
| **矩阵加速指令** | `FFMA` / `HFMA2` (内联 PTX) | `HFMA2` / Volta `HMMA` (`sm_70` 裸 SASS) | Volta `HFMA2` / `mma.sync` | Ampere Tensor Core `mma.sync` |
| **命令提交机制** | 单次 `SUBMIT_GPFIFO` ioctl | **0-syscall `USERD.GPPut` + BAR0 MMIO Doorbell** | `USERD` + MMIO Doorbell | `USERD` + MMIO Doorbell |
| **设备节点路径** | `/dev/nvmap` + `/dev/nvhost-*-gpu` | `/dev/nvidiactl` + `/dev/nvidia<N>` + `/dev/nvidia-uvm` | `/dev/nvhost-*-gpu` (L4T R32/R35) | `/dev/nvgpu/igpu0/*` (L4T R36) |
