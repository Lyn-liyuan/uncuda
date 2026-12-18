# Jetson Nano (`GM20B sm_53`) 实机单帧速度与统一物理内存评测：零 CUDA `Uncuda` vs 官方 NVIDIA CUDA / TensorRT 栈

> **评测准则**：所有数据均在同一台物理目标机 **NVIDIA Jetson Nano Developer Kit（`Tegra X1 GM20B sm_53`，128 CUDA Cores @ 921.6 MHz，4 GiB 共享统一物理内存 LPDDR4，L4T R32.7.2 / JetPack 4.6.2，`MAXN` 功耗模式）** 上，以**零并发争抢（顺序串行独占 GPU）**、**预热 OS 页缓存消除磁盘缓存抖动**、**相同 `rf-detr-nano` 权重（`384×384`，304 张量 / `102.44 MiB` FP32 源权重）**、**相同测试原图（`outputs/test_coco.jpg` -> 无损 `input.ppm` `640×425`）**、**相同预热与采样轮数（`warmup=3, iters=10`）** 实测获得。

---

## 1. 评测对象与端到端计时/计存口径

### 1.1 单帧端到端计时边界
所有被测引擎均包含**完整端到端单帧设备流水线**（计时起点为已驻留统一内存的 `640×425` 原始 RGB 图像输入，终点为 GPU 完成硬件同步且 CPU 可直接读取最终 `Top-K` 检测框）：
1. **图像预处理**：`640×425` RGB 双线性插值缩放（`align_corners=False`）至 `384×384` + ImageNet 均值方差归一化；
2. **主干与颈部**：12 层 Windowed/Global DINOv2 ViT 主干（`d_model=384, heads=6`）+ 4 阶段特征拼接 + P4 `C2f` MultiScaleProjector（含 6 个 `3×3` 卷积）；
3. **两阶段候选与可变形解码器**：Two-Stage Encoder Proposal `Top-300` 筛选 + 4D 正余弦位置编码 + 2 层 Shallow Multi-Scale Deformable Decoder（`d_model=256, ffn=2048`）；
4. **检测头与无 NMS 后处理**：分类/边框回归头 + `Top-64` Sigmoid 解码排序写回统一内存 + 硬件完成同步。

### 1.2 Jetson 统一物理内存（Unified Physical DRAM）计量准则
Jetson Nano (`Tegra X1`) 采用 **CPU 与 GPU 共享同一块 `4 GiB` (`3956.1 MiB`) 物理 LPDDR4** 的统一内存架构，但不同内存分配路径在 Linux `/proc/self/status` 中的可见性不同：
- **`mmap` 进用户态的 `/dev/nvmap` 物理页**（如 `uncuda` 的全部 GPU 缓冲区及 CUDA `cudaHostAllocMapped`）会直接计入进程的 `VmRSS` / `VmHWM`（归入 `RssFile`）；
- **仅设备端映射的 `cudaMalloc` 物理页**与 NVIDIA 驱动内部页池（`nvmap_page_pool`）**不执行 CPU `mmap`**，仅看 `VmRSS` 会漏计，而 L4T 内核在 `/proc/meminfo` 的 `MemAvailable` 中精确汇总了系统剩余可用统一物理页（含 `nvmap_page_pool` 空闲页）。
- 因此本评测同时采集三项硬指标交叉核验（并在启动进程前预热输入文件至页缓存、对 TensorRT 单独拆分**反序列化部署独立进程**避免计入 ONNX Builder 编译内存）：
  1. **`sys_mem_delta`（端到端真实统一物理内存总开销）**：进程 `main()` 首行（GPU/CUDA 初始化前）至稳态推理完成后的 `/proc/meminfo` `MemAvailable` 真实物理内存净消耗；
  2. **GPU 显式物理分配**：`uncuda` `/dev/nvmap` 原子字节计数（`nvmap_live` / `nvmap_peak`）与官方栈 `cudaMalloc` / `ICudaEngine` 显式缓冲区体积；
  3. **进程驻留峰值 `/proc/self/status`**：`VmHWM`（峰值 RSS）、`VmRSS`（稳态 RSS）、`RssAnon`（CPU 匿名堆/栈/CUDA 模块表）与 `RssFile`（动态库代码页 + `mmap` 显存页）。

---

## 2. 端到端单帧速度与总物理内存总览表

| 推理引擎 / 软件栈 | 交付体积与运行时依赖 | 冷启动总耗时<br>*(初始化 + 首帧预热)* | **端到端总物理内存**<br>*(`sys_mem_delta` / `VmHWM`)* | 单帧稳态耗时 (`10` 次)<br>`min` / **`p50`** / **`mean`** / `max` | 稳态吞吐<br>(`FPS`) | `Top-0 person` / `Top-1 skis`<br>*(相对 PyTorch FP32 Golden `IoU`)* |
|---|---|---|---|---|---|---|
| **`uncuda`（当前优化版 `HFMA2`）**<br>100% 纯 Rust 零 CUDA 裸 SASS<br>*(`158 QMD` 单 Pushbuffer + `HFMA2` 双缓冲 + Arena 复用)* | **`826 KiB`** 纯静态 musl ELF<br>（`0` 动态库依赖）+ `102.44 MiB` `.rfdw` | **`0.71 s`**<br>*(`0.41 s` 流式加载打包 + `0.30 s` 首帧)* | **`66.00 MiB`**<br>*(`VmHWM=65.73 MiB`，占整板 4GB 的 **1.67%**)* | `204.80` / **`205.13`** / **`205.10`** / `205.35 ms`<br>*(PTIMER 硅片净耗时 `205.56 ms`)* | **4.88 FPS**<br>*(全场最快)* | `0.951252` (**`IoU=0.999772`**)<br>`0.807915` (**`IoU=0.999777`**) |
| *`uncuda`（前序 FP32 基线 `8b4fec5`）*<br>*(`158 QMD` 单缓冲 FP32 GEMM)* | `681 KiB` 纯静态 musl ELF + `102.44 MiB` `.rfdw` | `0.86 s`<br>*(`0.27 s` + `0.59 s`)* | `~160 MiB`<br>*(`122.7 MiB` 权重 + `28.32 MiB` Arena + `6 MiB` IO)* | `384.03` / `384.63` / `384.50` / `384.92 ms` | 2.60 FPS | `0.950864` (`IoU=0.999992`)<br>`0.807533` (`IoU=0.999998`) |
| **Official CUDA 10.2 + cuBLAS 10.2.3 + cuDNN 8.2.1**<br>*(原生 C++/CUDA 融合 QKV，FP32)* | `258 KiB` ELF + `libcudart` / `libcublas` / `libcudnn` (**`>750 MiB`**) + `102.44 MiB` `.rfdw` | **`4.14 s`**<br>*(`2.58 s` 初始化 + `1.56 s` 首帧)* | **`1005.98 MiB`**<br>*(`VmHWM=1011.47 MiB`，**`15.2×` 于我们**)* | `257.69` / **`258.52`** / **`258.37`** / `259.17 ms`<br>*(CUDA Event `mean=257.78 ms`)* | **3.87 FPS** | `0.950864` (`IoU=0.999993`)<br>`0.807533` (`IoU=0.999999`) |
| **Official CUDA 10.2 + cuBLAS 10.2.3 + cuDNN 8.2.1**<br>*(原生 C++/CUDA 标准 3×Q/K/V，FP32)* | 同上 (**`>750 MiB`** 动态库) + `102.44 MiB` `.rfdw` | **`4.17 s`**<br>*(`2.56 s` 初始化 + `1.61 s` 首帧)* | **`971.14 MiB`**<br>*(`VmHWM=998.96 MiB`，**`14.7×` 于我们**)* | `258.21` / **`258.77`** / **`258.69`** / `259.45 ms`<br>*(CUDA Event `mean=258.16 ms`)* | **3.87 FPS** | `0.950864` (`IoU=0.999993`)<br>`0.807533` (`IoU=0.999999`) |
| **Official NVIDIA TensorRT 8.2.1.9 (FP32)**<br>*(`libnvinfer8` 独立反序列化部署进程)* | `libnvinfer8` / `libcudnn8` / `libcublas10` (**`>1.2 GiB`**) + **`206.89 MiB`** `.engine` | 离线编译 `121.77 s`；<br>部署加载 **`6.70 s`** *(`4.50 s` + `2.19 s`)* | **`1379.39 MiB`**<br>*(`VmHWM=1414.95 MiB`，**`20.9×` 于我们**；编译期峰值 `1991.35 MiB`)* | `261.08` / **`262.71`** / **`262.66`** / `264.21 ms`<br>*(CUDA Event `mean=262.48 ms`)* | **3.81 FPS** | `0.950863` (`IoU=0.999993`)<br>`0.807531` (`IoU=0.999998`) |
| **Official NVIDIA TensorRT 8.2.1.9 (FP16)**<br>*(`libnvinfer8`, `BuilderFlag::kFP16` 独立部署进程)* | 同上 (**`>1.2 GiB`** 动态库) + **`204.91 MiB`** `.engine` | 离线编译 `239.64 s`；<br>部署加载 **`5.14 s`** *(`4.41 s` + `0.74 s`)* | **`1061.14 MiB`**<br>*(`VmHWM=1233.32 MiB`，**`16.1×` 于我们**；编译期峰值 `1966.20 MiB`)* | `261.07` / **`264.67`** / **`264.82`** / `267.46 ms`<br>*(CUDA Event `mean=264.52 ms`)* | **3.78 FPS** | `0.951195` (`IoU=0.999824`)<br>`0.806736` (`IoU=0.998604`) |

> **核心结论**：
> - **单帧速度全面反超官方栈**：`uncuda` 稳态均值 **`205.10 ms` (`4.88 FPS`)** 比官方最优 `CUDA 10.2 + cuBLAS + cuDNN`（`258.37 ms`）**快 `1.260×`（单帧缩短 `53.27 ms` / `-20.6%`）**，比官方 `TensorRT 8.2.1.9`（`262.66 ms` FP32 / `264.82 ms` FP16）**快 `1.281× ~ 1.291×`（单帧缩短 `57.56 ~ 59.72 ms`）**！
> - **端到端物理内存节省 `93.2% ~ 95.2%`（`14.7× ~ 20.9×` 优势）**：在仅有 `4 GiB` 统一物理内存的 Jetson Nano 上，官方 `cuBLAS + cuDNN` 仅拉起句柄与模型即吞噬 **`971 ~ 1006 MiB`（约 `1 GiB`）**，官方 `TensorRT 8.2` 纯运行时部署吞噬 **`1061 ~ 1379 MiB`（在线构建峰值近 `2 GiB`）**；而 `uncuda` 进程 + GPU `/dev/nvmap` 端到端总物理内存仅 **`66.00 MiB`**，留出超过 `98%` 的系统可用内存供多路业务并发。

---

## 3. 统一物理内存深度拆解：为什么 `uncuda` 仅占 `66.00 MiB`（`14.7× ~ 20.9×` 优势）？

| 内存分项（Jetson Nano 稳态推理实测） | **`uncuda`**<br>*(零 CUDA 裸 SASS)* | **Official CUDA + cuBLAS + cuDNN**<br>*(Standard / Fused QKV)* | **Official TensorRT 8.2.1.9**<br>*(FP32 部署运行时)* | **Official TensorRT 8.2.1.9**<br>*(FP16 部署运行时)* |
|---|---|---|---|---|
| **GPU 权重常驻物理内存** | **`52.07 MiB`**<br>*(流式 QKV 融合 + `HFMA2` FP16 Tile 压缩，头部保真 FP32)* | `102.44 MiB` / `122.74 MiB`<br>*(未压缩 FP32 + 融合副本)* | `~206.89 MiB`<br>*(引擎内置权重与 Myelin 代码)* | `~204.91 MiB`<br>*(大部分 MatMul 仍回退 FP32)* |
| **GPU 激活特征图 Arena + Workspace** | **`10.17 MiB`**<br>*(按生命周期精细复用，0 临时 Workspace)* | `42.53 MiB` Arena<br>+ `1.56 MiB` cuDNN Winograd WS | `29.97 MiB` `ctx_act`<br>+ `1.80 MiB` Bindings | `30.04 MiB` `ctx_act`<br>+ `1.80 MiB` Bindings |
| **GPU 输入输出 & QMD/GPFIFO 控制区** | **`1.84 MiB`**<br>*(`0.78 MiB` IO + `1.06 MiB` 静态 QMD/SASS/PB)* | `0.78 MiB` Mapped IO | `0.78 MiB` Mapped IO | `0.78 MiB` Mapped IO |
| **GPU 显式缓冲区小计** | **`64.08 MiB`** *(`nvmap_peak = 64.08 MiB`)* | `147.32 MiB` / `167.62 MiB` | `~239.44 MiB` | `~237.53 MiB` |
| **进程匿名堆 + CUDA/cuBLAS/cuDNN/TRT 上下文 (`RssAnon`)** | **`0.94 MiB`**<br>*(仅纯 Rust 栈与轻量元数据，打包缓冲已即用即释)* | **`674.62 MiB`** / **`677.26 MiB`**<br>*(`cublasCreate`+`cudnnCreate` 解压巨型 SASS Fatbin 表)* | **`1015.22 MiB`**<br>*(`libnvinfer` + `cudnn` + `cublas` 双上下文全量驻留)* | **`770.65 MiB`**<br>*(`libnvinfer` + `cudnn` + `cublas` 运行时上下文)* |
| **进程文件映射页 (`RssFile`)** | **`64.79 MiB`**<br>*(已包含上述全部 `64.08 MiB` `mmap` `nvmap` 页 + `0.71 MiB` 静态 ELF)* | **`324.33 MiB`** / **`334.21 MiB`**<br>*(`libcublas.so` / `libcudnn_*.so` 共享库代码页)* | **`399.73 MiB`**<br>*(`libnvinfer.so.8` 等大型动态库代码页)* | **`279.04 MiB`**<br>*(`libnvinfer.so.8` 等动态库代码页)* |
| **进程峰值驻留 `VmHWM` (`VmRSS`)** | **`65.73 MiB`** (`65.73 MiB`) | `998.96 MiB` / `1011.47 MiB` | `1414.95 MiB` (`1414.95 MiB`) | `1233.32 MiB` (`1049.68 MiB`) |
| **系统统一物理内存净消耗 `sys_mem_delta`** | **`66.00 MiB`** (**`1.00×` 基准**) | **`971.14 MiB` (`14.7×`)** / **`1005.98 MiB` (`15.2×`)** | **`1379.39 MiB` (`20.9×`)** | **`1061.14 MiB` (`16.1×`)** |
| **占 Jetson Nano 整板 `4 GiB` 物理内存比例** | **`1.67%`** | **`24.5% ~ 25.4%`** | **`34.9%`** *(编译期峰值 `50.3%`)* | **`26.8%`** *(编译期峰值 `49.7%`)* |

### 内存压缩与零膨胀关键机制
1. **彻底消除 `~800 MiB ~ 1.1 GiB` 的闭源算子库 Fatbin 税**：在 JetPack 4.6 上，调用一次 `cublasCreate()` + `cudnnCreate()`（以及 TensorRT `createInferRuntime()`）会将 `libcublas`、`libcudnn_cnn_infer`、`libcudnn_ops_infer`、`libnvinfer` 中数千个预编译架构核函数索引与运行时页表载入进程匿名内存（仅 `RssAnon + RssFile` 就高达 `820 ~ 1150 MiB`）；而 `uncuda` 仅将当前引擎覆盖全部检测与实例分割的 **18 个裸 SASS 核函数（总计 `~234 KiB` 裸机器码）** 直接映射进 SMMU 代码页，`RssAnon` 仅 **`0.94 ~ 0.98 MiB`**。
2. **流式单 Slab 权重融合与 `HFMA2` Tile 打包（`122.7 MiB -> 52.07 MiB`）**：`LoadedFlatWeights::load_into_gpu` 通过仅 `~1.7 MiB` 的可复用主机暂存块（加载完毕立即 `drop` 归还）边读盘边完成 DINOv2 12 层 Q/K/V 权重融合与 `[ceil(N/64), ceil(K/16), 16, 64]` `f16` 硬件 Tile 重排（辅以 ARMv8 NEON `vcvt_f16_f32` 4 路硬件指令加速，耗时仅 `363.68 ms`），全程 `nvmap_peak == nvmap_live == 64.08 MiB`，**零瞬时内存尖峰**。
3. **跨阶段生命周期 Arena 精细复用（`28.32 MiB -> 10.17 MiB`）**：在不覆盖全部 6 个逐层 Golden 校验探针的前提下，让 Stem `im2col/patch_proj`、DINOv2 主干 Ping-Pong 激活、Projector `C2f` 瓶颈特征与 Deformable Decoder 工作区按拓扑生命周期共享同一块 `10.17 MiB` 物理 `nvmap` 区域。

---

## 4. 分阶段硬件耗时拆解与反超官方栈的微架构根因

对比 `uncuda detect --profile`（硬件 64-bit `PTIMER` 硅片时间戳）与 `cuda_official_bench --profile`（`cudaEventElapsedTime`）：

| 阶段 | **`uncuda` (`HFMA2`)**<br>*(当前零 CUDA 裸 SASS)* | 官方 `CUDA 10.2 + cuBLAS + cuDNN`<br>*(QKV-Fused 最优基线)* | `uncuda` 相对官方耗时差 | 微架构胜出/差异根因剖析 |
|---|---|---|---|---|
| **1. Stem** (`Resize+Norm+Im2Col+Proj`) | **`2.27 ms`** (1.1%) | `3.11 ms` (1.2%) | **`-0.84 ms` (`1.37×` 更快)** | `576×384×768` Patch 投影走 `HFMA2` 双缓冲 GEMM + 融合缩放 `Im2Col` |
| **2. DINOv2 12L Backbone** | **`167.82 ms`** (81.6%) | `217.42 ms` (84.4%) | **`-49.60 ms` (`1.30×` 更快)** | **决胜核心**：1) 双缓冲 `HFMA2` (`fma.rn.f16x2`) `64×64×16` GEMM 激活 GM20B `2×` 配对半精度吞吐（`471.86 GFLOPS` 峰值），突破 `cuBLAS` FP32 SGEMM `235.9 GFLOPS` 物理上限；2) `BR=64×BC=16` `f16`-SMEM FlashAttention-2 免除 `cuBLAS` 5 次核启动与 `[B,H,S,S]` 显存往返 |
| **3. P4 `C2f` Projector** | `14.10 ms` (6.9%) | **`10.86 ms`** (4.2%) | `+3.24 ms` | `conv3x3` 升级双缓冲 `HFMA2` Implicit-GEMM 后由 `13.93 ms` 降至 `10.43 ms`（零额外 Workspace），距消耗 `1.56 MiB` Workspace 的 cuDNN Winograd `F(2×2,3×3)` 仅差 `3.24 ms` |
| **4. Two-Stage Proposal** | `3.57 ms` (1.7%) | `3.45 ms` (1.3%) | `+0.12 ms` | 基本持平 |
| **5. Deformable Decoder (2L)** | **`14.59 ms`** (7.1%) | `19.30 ms` (7.5%) | **`-4.71 ms` (`1.32×` 更快)** | `300×2048` FFN 双缓冲 `HFMA2` GEMM + 单核融合 `ms_deform_ca_fused_kernel`（2 层共 `0.747 ms`）全面快于官方算子拆分链 |
| **6. Heads + Top-K Postproc** | **`3.21 ms`** (1.6%) | `3.33 ms` (1.3%) | **`-0.12 ms`** | 输出头保持原生 IEEE-754 FP32 权重与累加，确保分类置信度与框回归零退化 |
| **整网合计** | **`205.56 ms`** *(Wall **`205.10 ms`**)* | **`257.48 ms`** *(Wall **`258.37 ms`**)* | **`-53.27 ms` (`1.260×` 全面反超)** | **零闭源库依赖，速度比官方 `cuBLAS+cuDNN` 快 `26.0%`、比 `TensorRT 8.2` 快 `28.1%~29.1%`** |

### 核心微架构突破点

1. **为什么我们的裸 SASS `HFMA2` 能同时击败 `cuBLAS` 与 `TensorRT 8.2 FP16`？**
   - `GM20B (sm_53)` 没有 Volta+ Tensor Core，`cuBLAS` FP32 `maxwell_sgemm_128x64` 受限于单精度 FMA 管线（`128 Cores × 2 × 921.6 MHz = 235.93 GFLOPS`），`258.37 ms` 已接近其 FP32 硅片极限；而 TensorRT 8.2 在 `sm_53` 上针对 ViT 三维 `MatMul` 缺乏高效 `HFMA2` 融合策略且忌惮 `FP32<->FP16` Reformat 开销，导致其 `kFP16` 引擎（`204.91 MiB` vs FP32 `206.89 MiB`）几乎全回退至 FP32（`264.82 ms`）。
   - 我们在 `#![no_std]` Rust 内联 PTX 6.5 中直接手写 **`fma.rn.f16x2` (`HFMA2`) 双缓冲 Ping-Pong 核函数**：
     - 离线/加载期将线性层与 `3×3` 卷积权重预排为 `[n_tiles, k_tiles, 16, 64]` `f16` Tile，GPU 侧以 `LDG.128` 满带宽合并读取（权重带宽减半，寄存器 `94~96 regs` + 共享内存 `9216 B` 实现每 SMM **5 个并发 CTA / 640 活跃线程**隐藏 DRAM 延迟，`nvdisasm` 核验 **0 `PRMT` 字节重排、0 Local Memory Spill**）；
     - **分段主 FP32 累加器防漂移（`K_SEG = 64`）**：每 4 个 `BK=16` Tile 将 16 个 `f16x2` 局部寄存器对冲刷累加进 32 个 IEEE-754 **主 `FP32` 累加器**，彻底规避纯 FP16 长链累加在大维度（`K=768/1536/2048`）下的尾数下溢与饱和误差，同时保持 `LayerNorm`、Online Softmax、位置编码及最终检测头 100% 原生 `FP32`，使 `Top-0 person` (`IoU=0.999772`) 与 `Top-1 skis` (`IoU=0.999777`) 与官方 PyTorch FP32 Golden 高度重合（甚至优于 TensorRT 8.2 FP16 的 `IoU=0.998604`）。
2. **`BR=64 × BC=16` 半精度共享内存 FlashAttention-2**：
   - 将 Query 分块扩大至 `BR=64`（每线程寄存器驻留 `4` 条 Query），`Q` 与 `K` 共享内存均采用紧凑 `f16x2` 布局并以 `HFMA2` 计算 `QK^T`，将全部 12 层 DINOv2 全局/窗口注意力的 `K/V` 全局显存流量砍半，总耗时由 `68.49 ms` 压至 **`50.16 ms`**，同时保留全精度 `FP32` 在线重缩放 Softmax 与 `PV` 累加。

---

## 5. 全系列 6 档模型（`RF-DETR` 检测 & `RF-DETR-Seg` 实例分割）实机评测与 `PTIMER` 硅片剖析

在同一台 `4 GiB` Jetson Nano (`GM20B sm_53`) 上，采用同一个 `826 KiB` 纯静态 `uncuda` 二进制，在 `env -i` 零动态库环境下以**单模型顺序加载 -> 页缓存预热 -> `warmup=3, iters=10, --profile` -> 权重即刻释放**流程完成全系列 6 款模型的端到端实机验证：

### 5.1 端到端稳态耗时、静态图规模与统一物理内存水位总表

| 模型变体 | 分辨率与架构配置 | 静态 Pushbuffer | 权重压缩 (`FP32 -> Packed`) + Arena | **`nvmap_live` (`== peak`)** / `VmHWM` (`RssAnon`) | 系统内存净增量 `sys_mem_delta` | 稳态耗时 (`10` 次, `ms`)<br>`min` / **`p50`** / **`mean`** / `max` | 吞吐 (`FPS`) |
|---|---|---|---|---|---|---|---|
| **`rf-detr-nano`** | `384×384` (`p=16, win=2`)<br>`12L` Enc · `2L` Dec · `300Q` | `158` QMDs<br>(`1621` words = `6.33 KiB`) | `102.44 -> 52.07 MiB`<br>+ `10.17 MiB` Arena | **`64.08 MiB`** (`1.56%`)<br>`VmHWM=65.74 MiB` (`0.95 MiB`) | `65.94 MiB` | `204.33` / **`205.34`** / **`205.24`** / `205.45` | **`4.87 FPS`** |
| **`rf-detr-small`** | `512×512` (`p=16, win=2`)<br>`12L` Enc · `3L` Dec · `300Q` | `175` QMDs<br>(`1791` words = `7.00 KiB`) | `108.71 -> 55.56 MiB`<br>+ `18.05 MiB` Arena | **`75.45 MiB`** (`1.84%`)<br>`VmHWM=77.13 MiB` (`0.94 MiB`) | `70.62 MiB` | `395.39` / **`396.07`** / **`397.74`** / `413.28` | **`2.51 FPS`** |
| **`rf-detr-medium`** | `576×576` (`p=16, win=2`)<br>`12L` Enc · `4L` Dec · `300Q` | `192` QMDs<br>(`1961` words = `7.66 KiB`) | `114.73 -> 58.79 MiB`<br>+ `22.83 MiB` Arena | **`83.52 MiB`** (`2.04%`)<br>`VmHWM=85.20 MiB` (`0.96 MiB`) | `81.01 MiB` | `531.78` / **`532.01`** / **`532.11`** / `532.85` | **`1.88 FPS`** |
| **`rf-detr-seg-nano`** | `312×312` (`p=12, win=1`)<br>`4L` Dec · `4B` Seg (`78×78`) · `100Q` | `211` QMDs<br>(`2151` words = `8.40 KiB`) | `116.69 -> 59.25 MiB`<br>+ `25.25 MiB` Arena | **`86.33 MiB`** (`2.11%`)<br>`VmHWM=88.02 MiB` (`0.95 MiB`) | `93.48 MiB` | `330.80` / **`331.14`** / **`331.22`** / `331.82` | **`3.02 FPS`** |
| **`rf-detr-seg-small`** | `384×384` (`p=12, win=2`)<br>`4L` Dec · `4B` Seg (`96×96`) · `100Q` | `211` QMDs<br>(`2151` words = `8.40 KiB`) | `117.20 -> 59.75 MiB`<br>+ `37.66 MiB` Arena | **`99.33 MiB`** (`2.43%`)<br>`VmHWM=101.02 MiB` (`0.95 MiB`) | `101.48 MiB` | `444.62` / **`445.75`** / **`445.50`** / `446.08` | **`2.24 FPS`** |
| **`rf-detr-seg-medium`** | `432×432` (`p=12, win=2`)<br>`5L` Dec · `5B` Seg (`108×108`) · `200Q` | `231` QMDs<br>(`2351` words = `9.18 KiB`) | `123.57 -> 63.22 MiB`<br>+ `48.50 MiB` Arena | **`113.58 MiB`** (`2.77%`)<br>`VmHWM=115.29 MiB` (`0.98 MiB`) | `122.26 MiB` | `630.88` / **`631.92`** / **`631.79`** / `632.24` | **`1.58 FPS`** |

> 全系列 6 款模型（哪怕最大的 `rf-detr-seg-medium` `231 QMD` 像素级实例分割模型）在 `4 GiB` Jetson Nano 上均保持 **`nvmap_peak == nvmap_live`（零加载瞬时显存尖峰）**、**进程 `RssAnon < 1.0 MiB`**，最大常驻显存仅 **`113.58 MiB`（占整板 `2.77%`）**。

### 5.2 硬件 64-bit `PTIMER` 7 阶段硅片耗时全量拆解

| 模型变体 | `1.Stem` | `2.DINOv2_Backbone` | `3.Projector_C2f` | `4.TwoStage_Init` | `5.Deform_Decoder` | `6.Head_TopK` | `7.Seg_Mask_Head`<br>*(分割头子算子明细)* | **`PTIMER` 总跨度** |
|---|---|---|---|---|---|---|---|---|
| **`rf-detr-nano`** | `2.262 ms`<br>*(1.1%)* | `167.697 ms`<br>*(81.6%, 88 QMDs)* | `14.107 ms`<br>*(6.9%, 17 QMDs)* | `3.554 ms`<br>*(1.7%, 10 QMDs)* | `14.591 ms`<br>*(7.1%, 34 QMDs)* | `3.226 ms`<br>*(1.6%, 6 QMDs)* | — | **`205.44 ms`** |
| **`rf-detr-small`** | `3.962 ms`<br>*(1.0%)* | `336.966 ms`<br>*(85.1%, 88 QMDs)* | `24.522 ms`<br>*(6.2%, 17 QMDs)* | `4.865 ms`<br>*(1.2%, 10 QMDs)* | `22.568 ms`<br>*(5.7%, 51 QMDs)* | `3.208 ms`<br>*(0.8%, 6 QMDs)* | — | **`396.09 ms`** |
| **`rf-detr-medium`** | `5.090 ms`<br>*(1.0%)* | `455.495 ms`<br>*(85.6%, 88 QMDs)* | `31.613 ms`<br>*(5.9%, 17 QMDs)* | `5.790 ms`<br>*(1.1%, 10 QMDs)* | `30.752 ms`<br>*(5.8%, 68 QMDs)* | `3.273 ms`<br>*(0.6%, 6 QMDs)* | — | **`532.01 ms`** |
| **`rf-detr-seg-nano`** | `1.784 ms`<br>*(0.5%)* | `253.710 ms`<br>*(76.6%, 88 QMDs)* | `17.119 ms`<br>*(5.2%, 17 QMDs)* | `2.318 ms`<br>*(0.7%, 10 QMDs)* | `11.409 ms`<br>*(3.4%, 68 QMDs)* | `1.950 ms`<br>*(0.6%, 6 QMDs)* | **`42.929 ms`** *(13.0%, 19 QMDs)*<br>`dwconv3x3=8.31ms`, `mask_logits=3.44ms`, `upsample=0.79ms` | **`331.22 ms`** |
| **`rf-detr-seg-small`** | `2.617 ms`<br>*(0.6%)* | `337.157 ms`<br>*(75.6%, 88 QMDs)* | `24.535 ms`<br>*(5.5%, 17 QMDs)* | `3.003 ms`<br>*(0.7%, 10 QMDs)* | `12.099 ms`<br>*(2.7%, 68 QMDs)* | `2.111 ms`<br>*(0.5%, 6 QMDs)* | **`64.216 ms`** *(14.4%, 19 QMDs)*<br>`dwconv3x3=13.03ms`, `mask_logits=5.14ms`, `upsample=1.19ms` | **`445.74 ms`** |
| **`rf-detr-seg-medium`** | `3.336 ms`<br>*(0.5%)* | `455.189 ms`<br>*(72.0%, 88 QMDs)* | `31.575 ms`<br>*(5.0%, 17 QMDs)* | `4.849 ms`<br>*(0.8%, 10 QMDs)* | `29.182 ms`<br>*(4.6%, 85 QMDs)* | `2.481 ms`<br>*(0.4%, 6 QMDs)* | **`105.200 ms`** *(16.7%, 22 QMDs)*<br>`dwconv3x3=20.57ms`, `mask_logits=13.07ms`, `upsample=1.51ms` | **`631.81 ms`** |

### 5.3 对齐官方 PyTorch FP32 Golden 逐层与端到端框/分割掩码精度核验

| 模型变体 | `Projector` `max_err` | `Decoder` `max_err` | `Top-0 person` (`cls=1`)<br>Score (`GPU` vs `Ref`) · Box `IoU` · `MaskIoU` (`px acc`) | `Top-1 skis` (`cls=35`)<br>Score (`GPU` vs `Ref`) · Box `IoU` · `MaskIoU` (`px acc`) | Golden 判定 |
|---|---|---|---|---|---|
| **`rf-detr-nano`** | `1.09e-3` | `9.44e-3` | `0.951252` vs `0.950860` (`3.9e-4`) · **`IoU=0.999772`** (`0.021px`) | `0.807915` vs `0.807536` (`3.8e-4`) · **`IoU=0.999777`** (`0.008px`) | **`PASS`** |
| **`rf-detr-small`** | `3.05e-3` | `1.48e-2` | `0.956212` vs `0.957276` (`1.1e-3`) · **`IoU=0.999480`** (`0.086px`) | `0.828640` vs `0.831909` (`3.3e-3`) · **`IoU=0.997210`** (`0.056px`) | **`PASS`** |
| **`rf-detr-medium`** | `1.74e-3` | `1.11e-2` | `0.947746` vs `0.947363` (`3.8e-4`) · **`IoU=0.999793`** (`0.020px`) | `0.799925` vs `0.797354` (`2.6e-3`) · **`IoU=0.998488`** (`0.080px`) | **`PASS`** |
| **`rf-detr-seg-nano`** | `8.81e-4` | `9.73e-3` | `0.950738` vs `0.950367` (`3.7e-4`) · **`IoU=0.998925`**<br>**`MaskIoU=0.998951`** (`99.9890%`, `28566/28596px`) | `0.802983` vs `0.815037` (`1.2e-2`) · **`IoU=0.986297`**<br>**`MaskIoU=0.983007`** (`99.9710%`, `4626/4593px`) | **`PASS`** |
| **`rf-detr-seg-small`** | `1.04e-3` | `1.38e-2` | `0.954789` vs `0.954605` (`1.8e-4`) · **`IoU=0.999082`**<br>**`MaskIoU=0.999617`** (`99.9960%`, `28750/28747px`) | `0.842043` vs `0.841904` (`1.4e-4`) · **`IoU=0.996127`**<br>**`MaskIoU=0.996396`** (`99.9945%`, `4151/4158px`) | **`PASS`** |
| **`rf-detr-seg-medium`** | `8.47e-4` | `2.56e-2` | `0.950957` vs `0.950735` (`2.2e-4`) · **`IoU=0.998071`**<br>**`MaskIoU=0.999207`** (`99.9915%`, `29017/28994px`) | `0.751515` vs `0.753685` (`2.2e-3`) · **`IoU=0.989790`**<br>**`MaskIoU=0.985294`** (`99.9790%`, `3850/3845px`) | **`PASS`** |

---

## 6. JetPack 4.6 TensorRT 8.2 导出避坑记录（已固化至 `tools/export_trt82_onnx.py`）

在 JetPack 4.6.2（`TensorRT 8.2.1.9`）上直接导入官方 `rfdetr` 默认导出的 ONNX 会先后触发 3 个兼容性阻塞点，`tools/export_trt82_onnx.py` 已全部自动处理：

1. **ONNX Opset 16 `GridSample` 缺失**：TensorRT 8.2 内置 `libnvonnxparsers.so.8` 最高支持 ONNX IR v7 / Opset 14-15，不支持可变形注意力使用的 `GridSample`。脚本通过静态 `torch.cat` 1 像素零边界拼接 + `Floor + Clamp + index_select (Gather)` 双线性插值等价展开，与 `F.grid_sample` 实测 **`max_abs_err == 0.0`（逐比特精确一致）**；
2. **`F.pad` 动态形状张量触发 `IShuffleLayer` 报错**：PyTorch TorchScript ONNX 导出器将 `F.pad` 展开为 `Reshape([-1, 2])` 形状张量操作，触发 TensorRT 8.2 `IShuffleLayer applied to shape tensor must have 0 or 1 reshape dimensions`；改用静态 `torch.cat` 零填充后彻底消除 `Pad` 节点；
3. **TensorRT 8.2 Myelin 编译器 `const_ppg.cpp:1184` 内部 `Assertion '0' failed` 崩溃**：PyTorch 导出器因 `Slice` 步长限制跳过了部分位置编码常量折叠，未折叠的常量浮点一元算子传入 TensorRT 8.2 Myelin 优化器 `unop_fold<float>` 触发内部 `assert(0)` `SIGABRT`。在宿主机导出阶段通过 `onnxruntime` `ORT_ENABLE_BASIC` 预先折叠常量（节点数由 `2110` 精简至 `1298`）后，TensorRT 8.2 FP32 与 FP16 均可一键编译通过。

---

## 7. 一键复现命令

```bash
# 1. 运行零 CUDA uncuda 全系列检测 / 实例分割实机验证与硬件 PTIMER 剖析（支持 nano/small/medium/seg-nano/seg-small/seg-medium）
UNCUDA_CMD=segment RFDETR_WEIGHTS=weights/rf-detr-seg-small.rfdw \
  RFDETR_GOLDEN=outputs/seg-small/pytorch_golden.json \
  UNCUDA_EXTRA_ARGS="--warmup 3 --iters 10 --profile" \
  ./scripts/deploy_and_verify.sh user@jetson-host

# 2. 运行零 CUDA uncuda vs 官方 CUDA 10.2 + cuBLAS + cuDNN 实机速度与物理内存对比评测（强制超时与自动清理）
./scripts/bench_official_cuda.sh user@jetson-host

# 3. （可选）在本机导出 TensorRT 8.2 兼容且预折叠常量的 ONNX，并连同 TensorRT 8.2 FP32/FP16 独立部署进程一并评测
python3 tools/export_trt82_onnx.py --variant nano --out-dir /tmp/rfdetr_trt82_onnx
WITH_TRT=1 SAVE_VIS=1 RFDETR_ONNX=/tmp/rfdetr_trt82_onnx/rfdetr-nano.onnx ./scripts/bench_official_cuda.sh user@jetson-host
```
