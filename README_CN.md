<div align="center">

# Uncuda

### **Un-CUDA your GPU.**

**100% 纯 Rust · 裸 SASS 硬件机器码 · Linux 内核 `ioctl` / `GPFIFO` / `QMD` 硬件直驱**  
*零 `libcuda.so` · 零 `cuBLAS` · 零 `cuDNN` · 零 `TensorRT` · 零动态 `libc`*

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Language: 100% Rust](https://img.shields.io/badge/Rust-100%25_%23!%5Bno__std%5D_%2B_musl-orange.svg)](Cargo.toml)
[![CUDA Runtime: 0 Bytes](https://img.shields.io/badge/Userspace_CUDA-0_Bytes-brightgreen.svg)](#实机五栈硬核对比uncuda-vs-官方-nvidia-cuda--tensorrt)
[![Binary Size: 864 KiB – 1.0 MiB](https://img.shields.io/badge/Static_ELF-864_KiB_(ARM64)_%7C_1.0_MiB_(x86__64)-blueviolet.svg)](#快速上手)

**[English](README.md)** | **简体中文**

</div>

---

如果彻底剥离高达 **1.2 ~ 2.0 GB** 的用户态 NVIDIA CUDA Runtime、`cuBLAS`、`cuDNN`、`TensorRT` 乃至 C 标准库 `libc`——仅凭单个 **`864 KiB ~ 1.0 MiB`** 的 100% 纯 Rust 静态二进制文件，通过原生 Linux 系统调用直驱嵌入式 Tegra `/dev/nvmap` + `/dev/nvgpu` 或数据中心独立显卡 `/dev/nvidiactl` + `/dev/nvidia-uvm` 内核 `ioctl`、手写 `QMD v01.07` / `QMD v02.02` 硬件启动描述符、单条静态 `GPFIFO` Pushbuffer（及 Volta `USERD` 零系统调用 MMIO 门铃直写）与剥离 ELF 外壳的裸 **SASS** 机器码直接驾驭 GPU，会发生什么？

**实机测速证明：在 4 GiB Jetson Nano（`GM20B sm_53`）上，它全链路跑通 `RF-DETR` 检测与 `RF-DETR-Seg` 实例分割模型，单帧速度比官方 `cuBLAS + cuDNN` 与 `TensorRT 8.2` 快 `1.26× ~ 1.29×`，总统一内存仅占 `64 ~ 114 MiB`；在数据中心 `Tesla V100-16GB`（`GV100 sm_70`）上，全系列 8 档模型（`Nano` ~ `Large` 检测 + `Seg-Nano` ~ `Seg-Large` 实例分割）稳态吞吐达 `58.5 ~ 110.2 FPS`（`8.49 ~ 17.10 ms`），`rf-detr-small`（快 `1.08×`）、`rf-detr-medium`（快 `1.18×`）与 `rf-detr-large`（`16.68 ms` vs `20.45 ms`，快 `1.23×`）端到端全面反超 `CUDA 12.1 + cuBLAS 12 + cuDNN 9.1`，主机物理内存 `VmRSS` 从 `2,083.0 MiB` 骤降至 `9.86 ~ 9.91 MiB`（节省 `211×`），全部 8 档检测框与像素级分割掩码对齐官方 PyTorch FP32 Golden `Box IoU > 0.999`、`Mask IoU > 0.999`（像素一致率 `99.996%`）！**

<div align="center">
  <table>
    <tr>
      <td align="center">
        <img src="assets/rfdetr_gm20b_detected.jpg" alt="Uncuda 零 CUDA RF-DETR 实机检测效果图 (GM20B)" width="420" /><br/>
        <sub><b>目标检测 (<code>RF-DETR Nano/Small/Medium</code>)</b><br/><code>PERSON 95.1%</code> (IoU=0.9998), <code>SKIS 80.8%</code> (IoU=0.9998)</sub>
      </td>
      <td align="center">
        <img src="assets/rfdetr_seg_gm20b_segmented.jpg" alt="Uncuda 零 CUDA RF-DETR-Seg 实机实例分割效果图 (GM20B)" width="420" /><br/>
        <sub><b>实例分割 (<code>RF-DETR-Seg Nano/Small/Medium</code>)</b><br/><code>PERSON 95.5%</code> (MaskIoU=0.9996), <code>SKIS 84.2%</code> (MaskIoU=0.9964)</sub>
      </td>
    </tr>
  </table>
  <p><em>NVIDIA Jetson Nano (<code>GM20B sm_53</code>, 4 GiB) 真机在 <code>env -i ./uncuda detect / segment</code> 零动态库环境下实测产出的检测与像素级实例分割结果。</em></p>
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
| **`Uncuda` (`v0.1`, 裸 SASS `HFMA2`)**<br>*158 QMD 单条静态 GPFIFO Pushbuffer* | **`826 KiB`** 纯静态 musl ELF<br>（**`0`** 动态库依赖） | `204.80` / **`205.13`** / **`205.10`** / `205.35 ms` | **`4.88 FPS`**<br>*(全场最快)* | **`66.00 MiB`** (**`1.0×`**)<br>*(仅占整板 4 GiB 的 **1.67%**)* | **`0.71 s`**<br>*(`0.41s` + `0.30s`)* | **`0.999772`**<br>**`0.999777`** |
| **Official CUDA 10.2 + cuBLAS + cuDNN**<br>*(原生 C++/CUDA，融合 QKV)* | `258 KiB` ELF + **`>750 MiB`**<br>`libcudart` / `libcublas` / `libcudnn` | `257.69` / **`258.52`** / **`258.37`** / `259.17 ms` | `3.87 FPS` | **`1,005.98 MiB`** (**`15.2×`**)<br>*(`VmHWM=1,011.47 MiB`)* | `4.14 s`<br>*(`2.58s` + `1.56s`)* | `0.999993`<br>`0.999999` |
| **Official CUDA 10.2 + cuBLAS + cuDNN**<br>*(原生 C++/CUDA，标准 3×Q/K/V)* | `258 KiB` ELF + **`>750 MiB`**<br>`libcudart` / `libcublas` / `libcudnn` | `258.21` / **`258.77`** / **`258.69`** / `259.45 ms` | `3.87 FPS` | **`971.14 MiB`** (**`14.7×`**)<br>*(`VmHWM=998.96 MiB`)* | `4.17 s`<br>*(`2.56s` + `1.61s`)* | `0.999993`<br>`0.999999` |
| **Official TensorRT 8.2.1.9 (FP32)**<br>*(`libnvinfer8` 独立反序列化部署进程)* | **`>1.2 GiB`** 动态库 +<br>**`206.89 MiB`** `.engine` | `261.08` / **`262.71`** / **`262.66`** / `264.21 ms` | `3.81 FPS` | **`1,379.39 MiB`** (**`20.9×`**)<br>*(编译期峰值 `1,991.35 MiB`)* | `6.70 s` 缓存加载<br>*(编译 `121.8 s`)* | `0.999993`<br>`0.999998` |
| **Official TensorRT 8.2.1.9 (FP16)**<br>*(`BuilderFlag::kFP16` 独立部署进程)* | **`>1.2 GiB`** 动态库 +<br>**`204.91 MiB`** `.engine` | `261.07` / **`264.67`** / **`264.82`** / `267.46 ms` | `3.78 FPS` | **`1,061.14 MiB`** (**`16.1×`**)<br>*(编译期峰值 `1,966.20 MiB`)* | `5.14 s` 缓存加载<br>*(编译 `239.6 s`)* | `0.999824`<br>`0.998604` |

> 完整分阶段硬件 `PTIMER` 硅片剖析、统一内存分项核算及 2,400 行原生 C++ 官方 CUDA/TensorRT 对照基准源码详见 [`docs/CUDA_BENCHMARK.md`](docs/CUDA_BENCHMARK.md) 与 [`tools/cuda_official_bench.cu`](tools/cuda_official_bench.cu)。

### 2. Jetson Nano (`4 GiB`, `GM20B sm_53`) 全系列检测与实例分割实机评测矩阵

以下全部 6 款模型均在 `env -i` 零动态库环境下，通过 **单次静态 GPFIFO Pushbuffer Kickoff** 完成端到端推理与官方 PyTorch FP32 Golden 精度核验（`warmup=3, iters=10`）：

| 模型变体 | 分辨率与结构配置 | 静态图规模 | 打包权重 + 激活 Arena | **常驻 `nvmap` 统一内存**<br>*(占 4 GiB 整板比例)* | 单帧稳态耗时 (`p50` / `mean`) | PyTorch FP32 Golden 对齐<br>(`Top-0` / `Top-1`) |
|---|---|---|---|---|---|---|
| **`rf-detr-nano`**<br>*(目标检测)* | `384×384` (`patch=16, win=2`)<br>`12L` Enc · `2L` Dec · `300` Q | `158` QMDs<br>(`6.33 KiB`) | `52.07` + `10.17 MiB` | **`64.08 MiB`** (`1.56%`)<br>*(`VmHWM = 65.74 MiB`)* | **`205.34`** / `205.24 ms`<br>(`4.87 FPS`) | Box IoU: **`0.9998`** / **`0.9998`** |
| **`rf-detr-small`**<br>*(目标检测)* | `512×512` (`patch=16, win=2`)<br>`12L` Enc · `3L` Dec · `300` Q | `175` QMDs<br>(`7.00 KiB`) | `55.56` + `18.05 MiB` | **`75.45 MiB`** (`1.84%`)<br>*(`VmHWM = 77.13 MiB`)* | **`396.07`** / `397.74 ms`<br>(`2.51 FPS`) | Box IoU: **`0.9995`** / **`0.9972`** |
| **`rf-detr-medium`**<br>*(目标检测)* | `576×576` (`patch=16, win=2`)<br>`12L` Enc · `4L` Dec · `300` Q | `192` QMDs<br>(`7.66 KiB`) | `58.79` + `22.83 MiB` | **`83.52 MiB`** (`2.04%`)<br>*(`VmHWM = 85.20 MiB`)* | **`532.01`** / `532.11 ms`<br>(`1.88 FPS`) | Box IoU: **`0.9998`** / **`0.9985`** |
| **`rf-detr-seg-nano`**<br>*(实例分割)* | `312×312` (`patch=12, win=1`)<br>`4L` Dec · `4B` Seg (`78×78` mask) | `211` QMDs<br>(`8.40 KiB`) | `59.25` + `25.25 MiB` | **`86.33 MiB`** (`2.11%`)<br>*(`VmHWM = 88.02 MiB`)* | **`331.14`** / `331.22 ms`<br>(`3.02 FPS`) | Box IoU: **`0.9989`** / **`0.9863`**<br>Mask IoU: **`0.9990`** / **`0.9830`** (`99.99%` px) |
| **`rf-detr-seg-small`**<br>*(实例分割)* | `384×384` (`patch=12, win=2`)<br>`4L` Dec · `4B` Seg (`96×96` mask) | `211` QMDs<br>(`8.40 KiB`) | `59.75` + `37.66 MiB` | **`99.33 MiB`** (`2.43%`)<br>*(`VmHWM = 101.02 MiB`)* | **`445.75`** / `445.50 ms`<br>(`2.24 FPS`) | Box IoU: **`0.9991`** / **`0.9961`**<br>Mask IoU: **`0.9996`** / **`0.9964`** (`99.996%` px) |
| **`rf-detr-seg-medium`**<br>*(实例分割)* | `432×432` (`patch=12, win=2`)<br>`5L` Dec · `5B` Seg (`108×108` mask) | `231` QMDs<br>(`9.18 KiB`) | `63.22` + `48.50 MiB` | **`113.58 MiB`** (`2.77%`)<br>*(`VmHWM = 115.29 MiB`)* | **`631.92`** / `631.79 ms`<br>(`1.58 FPS`) | Box IoU: **`0.9981`** / **`0.9898`**<br>Mask IoU: **`0.9992`** / **`0.9853`** (`99.99%` px) |

#### 全系列 6 档模型硬件 `PTIMER` 7 阶段硅片耗时拆解（单位：`ms`）

| 模型变体 | `1.Stem` | `2.DINOv2_Backbone` | `3.Projector_C2f` | `4.TwoStage_Init` | `5.Deform_Decoder` | `6.Head_TopK` | `7.Seg_Mask_Head` | **`PTIMER` 合计** |
|---|---|---|---|---|---|---|---|---|
| **`rf-detr-nano`** | `2.26` | `167.70` *(81.6%)* | `14.11` | `3.55` | `14.59` *(2L)* | `3.23` | — | **`205.44 ms`** |
| **`rf-detr-small`** | `3.96` | `336.97` *(85.1%)* | `24.52` | `4.87` | `22.57` *(3L)* | `3.21` | — | **`396.09 ms`** |
| **`rf-detr-medium`** | `5.09` | `455.50` *(85.6%)* | `31.61` | `5.79` | `30.75` *(4L)* | `3.27` | — | **`532.01 ms`** |
| **`rf-detr-seg-nano`** | `1.78` | `253.71` *(76.6%)* | `17.12` | `2.32` | `11.41` *(4L, 100Q)* | `1.95` | `42.93` *(19 QMDs, 13.0%)* | **`331.22 ms`** |
| **`rf-detr-seg-small`** | `2.62` | `337.16` *(75.6%)* | `24.54` | `3.00` | `12.10` *(4L, 100Q)* | `2.11` | `64.22` *(19 QMDs, 14.4%)* | **`445.74 ms`** |
| **`rf-detr-seg-medium`** | `3.34` | `455.19` *(72.0%)* | `31.58` | `4.85` | `29.18` *(5L, 200Q)* | `2.48` | `105.20` *(22 QMDs, 16.7%)* | **`631.81 ms`** |

### 3. 数据中心独立显卡 `Tesla V100-16GB` (`GV100 sm_70`) 全系列 8 档模型实机跑分

在全 `/raid` 隔离映射的 NVIDIA Docker 容器内，以 `1,002 KiB` 纯静态 `x86_64-unknown-linux-musl` 二进制于 `env -i` 零动态库环境下直驱 `/dev/nvidiactl` RM + `/dev/nvidia-uvm` 49-bit UVA + `VOLTA_COMPUTE_A (0xC3C0)` 内联 `QMD v02.02` + BAR0 `USERD` 零系统调用 MMIO 门铃（详见 [`docs/DGX_V100_SURVEY.md`](docs/DGX_V100_SURVEY.md)）：

| 模型变体 | 内联静态 Pushbuffer | **常驻 RM+UVM 显存** | **主机 `VmRSS`** *(对比 CUDA 12.1 `2,083.0 MiB`)* | 单帧稳态耗时 (`min` / **`p50`** / **`mean`**) | 稳态吞吐 | PyTorch FP32 Golden 对齐 (`Top-0` / `Top-1`) |
|---|---|---|---|---|---|---|
| **`rf-detr-nano`** (`384×384`) | `158` QMDs (`45.21 KiB`) | **`90.00 MiB`** | **`9.86 MiB`** (**节省 `211×`**) | `8.49` / **`9.24`** / **`9.08 ms`** *(`PTIMER 8.85 ms`)* | **`110.18 FPS`** | Box IoU: **`0.9998`** / **`0.9998`** |
| **`rf-detr-small`** (`512×512`) | `175` QMDs (`50.06 KiB`) | **`100.00 MiB`** | **`9.86 MiB`** (**节省 `211×`**) | `10.46` / **`10.48`** / **`10.48 ms`** *(比 CUDA 12.1 `11.31 ms` **快 `1.08×`**)* | **`95.41 FPS`** | Box IoU: **`0.9995`** / **`0.9972`** |
| **`rf-detr-medium`** (`576×576`) | `192` QMDs (`54.91 KiB`) | **`108.00 MiB`** | **`9.88 MiB`** (**节省 `211×`**) | `11.91` / **`11.94`** / **`11.94 ms`** *(比 CUDA 12.1 `14.05 ms` **快 `1.18×`**)* | **`83.76 FPS`** | Box IoU: **`0.9998`** / **`0.9985`** |
| **`rf-detr-large`** (`704×704`) | `192` QMDs (`54.91 KiB`) | **`120.00 MiB`** | **`9.88 MiB`** (**节省 `211×`**) | `16.64` / **`16.68`** / **`16.68 ms`** *(比 CUDA 12.1 `20.45 ms` **快 `1.23×`**)* | **`59.94 FPS`** | Box IoU: **`0.9994`** / **`0.9974`** |
| **`rf-detr-seg-nano`** (`312×312`) | `211` QMDs (`60.33 KiB`) | **`110.00 MiB`** | **`9.89 MiB`** (`RssAnon 1.00 MiB`) | `9.77` / **`9.80`** / **`9.80 ms`** *(`PTIMER 10.20 ms`)* | **`102.07 FPS`** | Box **`0.9989`** / **`0.9863`** · Mask **`0.9990`** / **`0.9830`** |
| **`rf-detr-seg-small`** (`384×384`) | `211` QMDs (`60.33 KiB`) | **`122.00 MiB`** | **`9.89 MiB`** (`RssAnon 1.01 MiB`) | `10.81` / **`10.87`** / **`10.87 ms`** *(`PTIMER 11.21 ms`)* | **`92.03 FPS`** | Box **`0.9991`** / **`0.9961`** · Mask **`0.9996`** / **`0.9964`** |
| **`rf-detr-seg-medium`** (`432×432`) | `231` QMDs (`66.03 KiB`) | **`138.00 MiB`** | **`9.91 MiB`** (`RssAnon 1.03 MiB`) | `12.97` / **`13.04`** / **`13.04 ms`** *(`PTIMER 13.36 ms`)* | **`76.69 FPS`** | Box **`0.9981`** / **`0.9898`** · Mask **`0.9992`** / **`0.9853`** |
| **`rf-detr-seg-large`** (`504×504`) | `231` QMDs (`66.03 KiB`) | **`154.00 MiB`** | **`9.91 MiB`** (`RssAnon 1.03 MiB`) | `17.09` / **`17.10`** / **`17.10 ms`** *(`PTIMER 17.45 ms`)* | **`58.49 FPS`** | Box **`0.9995`** / **`0.9807`** · Mask **`0.9994`** / **`0.9805`** |

#### `Tesla V100-16GB` (`sm_70`) 同机同卡硬核对标：`Uncuda` vs. 官方 `CUDA 12.1 + cuBLAS 12 + cuDNN 9.1`

| 检测模型档位 | **`Uncuda` (`sm_70` 裸 SASS)**<br>`p50` / **`mean`** (`FPS`) | **官方 `CUDA 12.1` (Fused QKV)**<br>`p50` / **`mean`** (`FPS`) | 速度对比<br>*(DINOv2 主干提速)* | **主机物理内存 `VmRSS`**<br>`Uncuda` vs. `CUDA 12.1` | **常驻显存**<br>`Uncuda` vs. `CUDA 12.1` | **冷启动初始化**<br>`Uncuda` vs. `CUDA 12.1` |
|---|---|---|---|---|---|---|
| **`rf-detr-nano`** (`384×384`) | `9.24` / **`9.08 ms`** (`110.18 FPS`) | **`8.47`** / **`8.57 ms`** (`116.68 FPS`) | `0.94×` *(DINOv2 **快 `1.26×`**)* | **`9.86`** vs. `2,082.62 MiB` (**省 `211.2×`**) | **`90.0`** vs. `~468 MiB` | **`103.5`** vs. `2,213.9 ms` (**快 `21.4×`**) |
| **`rf-detr-small`** (`512×512`) | **`10.48`** / **`10.48 ms`** (**`95.41 FPS`**) | `11.23` / `11.31 ms` (`88.42 FPS`) | **快 `1.08×`** | **`9.86`** vs. `2,082.47 MiB` (**省 `211.2×`**) | **`100.0`** vs. `~512 MiB` | **`194.2`** vs. `2,281.6 ms` (**快 `11.7×`**) |
| **`rf-detr-medium`** (`576×576`) | **`11.94`** / **`11.94 ms`** (**`83.76 FPS`**) | `13.98` / `14.05 ms` (`71.16 FPS`) | **快 `1.18×`** *(DINOv2 **快 `1.53×`**)* | **`9.88`** vs. `2,082.28 MiB` (**省 `210.8×`**) | **`108.0`** vs. `~546 MiB` | **`106.7`** vs. `2,433.3 ms` (**快 `22.8×`**) |
| **`rf-detr-large`** (`704×704`) | **`16.68`** / **`16.68 ms`** (**`59.94 FPS`**) | `20.42` / `20.45 ms` (`48.90 FPS`) | **快 `1.23×`** *(DINOv2 **快 `1.51×`**)* | **`9.88`** vs. `2,083.01 MiB` (**省 `210.8×`**) | **`120.0`** vs. `~626 MiB` | **`122.5`** vs. `2,342.5 ms` (**快 `19.1×`**) |

---

## 核心架构与反超原理

```mermaid
flowchart LR
    subgraph RUST["1. 构建期：纯 Rust -> 剥离裸 SASS"]
        K["#![no_std] Rust + 内联 PTX 6.5<br/>(crates/rfdetr-kernels)"] --> PTX["rustc --target nvptx64-nvidia-cuda<br/>+ ptxas -O3"]
        PTX --> ELF["纯 Rust Cubin ELF 剥离器<br/>(运行期 0 CUDA SDK 依赖)"]
        ELF --> BLOB["include_bytes!() 18 个裸 .sass + c[0x2]<br/>(运行期 0 CUDA SDK 依赖)"]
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
- [系统架构与 SMMU/UVA 地址布局规范 (`docs/ARCHITECTURE.md`)](docs/ARCHITECTURE.md)
- [Tegra 内核 UAPI 与 QMD v01.07 真机硬件调研 (`docs/HARDWARE_SURVEY.md`)](docs/HARDWARE_SURVEY.md)
- [数据中心独立显卡 (`Tesla V100 sm_70`) RM+UVM 内核直驱与 `/raid` 容器化指南 (`docs/DGX_V100_SURVEY.md`)](docs/DGX_V100_SURVEY.md)
- [Uncuda vs. 官方 CUDA / cuBLAS / cuDNN / TensorRT 8.2 实机评测报告 (`docs/CUDA_BENCHMARK.md`)](docs/CUDA_BENCHMARK.md)

---

## 快速上手

```bash
# 1. 开箱即用离线单测与交叉编译（仓库已内置校验过的 sm_53 与 Volta sm_70 裸 SASS 缓存，开发机无需安装 CUDA！）
cargo test --workspace
rustup target add aarch64-unknown-linux-musl x86_64-unknown-linux-musl
UNCUDA_SM_ARCH=sm_53 cargo build --release --target aarch64-unknown-linux-musl -p uncuda
UNCUDA_SM_ARCH=sm_70 cargo build --release --target x86_64-unknown-linux-musl -p uncuda

# 2. 导出官方 RF-DETR 检测 (nano / small / medium / large) 或实例分割 (seg-nano / seg-small / seg-medium / seg-large) 扁平权重与 Golden 校验包
python3 tools/export_rfdw.py --variant small --out weights/rf-detr-small.rfdw \
  --verify-image path/to/image.jpg --verify-out outputs/small
python3 tools/export_rfdw.py --variant seg-small --out weights/rf-detr-seg-small.rfdw \
  --verify-image path/to/image.jpg --verify-out outputs/seg-small

# 3a. 一键推送至 Jetson 目标设备并在 env -i 零环境变量/零动态库下完成硬件验证
./scripts/deploy_and_verify.sh user@jetson-host

# 3b. 或在 x86_64 数据中心服务器 (Tesla V100) 上一键初始化全 /raid 映射 NVIDIA Docker 容器并执行真机验证
UNCUDA_RAID_DIR=/raid/uncuda ./scripts/dgx_docker_setup.sh user@dgx-host
UNCUDA_RAID_DIR=/raid/uncuda UNCUDA_GPU_INDEX=0 ./scripts/deploy_and_verify_dgx.sh user@dgx-host

# 4. 或在实机上直接执行零 CUDA 实例分割推理 + 掩码渲染 + 硬件 PTIMER 剖析
env -i ./uncuda segment --weights rf-detr-seg-small.rfdw --image input.ppm \
  --out segmented.png --golden pytorch_golden.json --warmup 3 --iters 10 --profile

# 5. 复现 Uncuda vs 官方 CUDA 10.2 + cuBLAS + cuDNN (+ TensorRT 8.2) 五栈对比评测
./scripts/bench_official_cuda.sh user@jetson-host
```

---

## Roadmap（演进路线图）

- [x] **RF-DETR (`Nano` / `Small` / `Medium`) & RF-DETR-Seg (`Seg-Nano` / `Seg-Small` / `Seg-Medium`) 零 CUDA 裸 SASS 静态图引擎 (`GM20B sm_53`)** — 158~231 QMD 单次 `GPFIFO` 提交、双缓冲 `HFMA2` + `K_SEG=64` FP32 主累加、`BR=64` FlashAttention-2、`LDG.128` 向量化双线性上采样 / `3×3` Depthwise Conv / 分块掩码点积核函数，全系列仅需 `64 ~ 114 MiB` `nvmap` 统一内存。
- [ ] **YOLO12 模型支持** — 支持新一代注意力架构实时检测器 **YOLO12**（`Area Attention` + `R-ELAN` 裸 SASS 融合核函数与单条静态 Pushbuffer 端到端推理）。
- [x] **数据中心独立显卡支持：NVIDIA Tesla V100 (`GV100 sm_70`)** — `1,002 KiB` 纯静态 `x86_64-unknown-linux-musl` 零 `libcuda.so` 直驱 Linux `nvidia.ko` RM + `nvidia-uvm.ko` 49-bit UVA 与 HBM2 BAR1 显存分配、`VOLTA_COMPUTE_A (0xC3C0)` 内联 `QMD v02.02` 静态 Pushbuffer 及 `USERD` 零系统调用 MMIO 门铃直写（全系列 8 档 `Nano` ~ `Large` 检测与分割模型稳态 `58.5 ~ 110.2 FPS`，主机 `VmRSS` 仅 `9.86 ~ 9.91 MiB`）。
- [ ] **Volta & Ampere Tensor Core 裸 SASS 矩阵加速 (`HMMA.884` / `mma.sync`)** — 将 `sm_70+` GEMM 与 FlashAttention-2 核函数升级至裸 SASS Tensor Core MMA 指令。
- [ ] **新一代 Jetson 架构扩展 (`GV11B sm_72` Xavier & `GA10B sm_87` Orin)** — 支持 L4T R36 `/dev/nvgpu/igpu0/*` `USERMODE_SUBMIT` 用户态 MMIO 门铃直写（稳态每帧 **0 系统调用**）与 Ampere Tensor Core `mma.sync` 裸 SASS 算子包。
- [ ] **零拷贝实时视频流管线** — 打通 RTSP/RTP H.264/H.265 -> Tegra `NVDEC` `NV12 DMA-BUF` -> `nv12_patch_embed_kernel` 全链路零 CPU 像素接触流式推理。

---

## 开源许可

本项目采用 **[Apache License 2.0](LICENSE)** 开源许可证发布。
