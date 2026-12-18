# Jetson 真机硬件与内核 UAPI 实测调研报告 (`GM20B sm_53`)

> **调研原则**：所有硬件参数、设备节点权限、内核 ioctl 编号、GPU 虚拟地址（SMMU VA）布局与 QMD 描述符格式均通过 `ssh user@jetson-host` 在目标真机上直接调用内核 ioctl 与离线反汇编工具链实测核验，零主观臆测。

---

## 1. 目标真机硬件与系统实况

经读取目标设备 `/proc/device-tree/model`、`/etc/nv_tegra_release` 以及直接向 `/dev/nvhost-ctrl-gpu` 发送 `NVGPU_GPU_IOCTL_GET_CHARACTERISTICS` (`_IOWR('G', 5, 16)`) 核实，目标设备真实硬件规格如下：

| 维度 | 实测值 | 内核 / 寄存器返回值 | 架构影响与适配策略 |
|---|---|---|---|
| **设备型号** | **NVIDIA Jetson Nano Developer Kit** | `BOARD: t210ref` | Tegra X1 (`T210`) 统一物理内存 SoC |
| **CPU 架构** | 4x ARM Cortex-A57 (`aarch64`, r1p1) | `102 MHz – 1479 MHz`, ASIMD/NEON | 纯静态 `aarch64-unknown-linux-musl` + `+neon` |
| **统一物理内存** | `4,051,048 KB` (~4 GiB LPDDR4) | CPU 与 GPU 共享物理 DRAM + SMMU | 零 PCIe 拷贝，`nvmap` 统一句柄直通 CPU/GPU/NVDEC |
| **操作系统 / 内核** | **L4T R32.7.2** (`GCID: 30192233`) | `Linux 4.9.253-tegra #1 SMP PREEMPT` | 采用 L4T R32 `nvhost-*-gpu` 节点拓扑（兼容层同时支持 R35/R36 `/dev/nvgpu/igpu0/*`） |
| **GPU 核心代号** | **`gm20b`** (Maxwell 第 2 代嵌入式 GPU) | `arch=0x120 (GM200)`, `impl=0x0b (GM20B)`, `rev=0xa1` | 1 GPC × 2 TPC (128 CUDA Cores), 256 KiB L2 Cache, 最高 `921.6 MHz` |
| **SM 指令集版本** | **SM 5.3 (`sm_53`)** | `sm_arch_sm_version=0x503`, `spa_version=0x503` | `rustc --target nvptx64-nvidia-cuda -C target-cpu=sm_53 -C target-feature=+ptx65` |
| **硬件引擎 Class** | Compute `0xB1C0` / GPFIFO `0xB06F` / DMA `0xB0B5` / I2M `0xA140` | `MAXWELL_COMPUTE_B` (`0xb1c0`) | 采用 **QMD v01.07**（48 words / 256B 对齐）；HAL 同时抽象 Volta `0xC3C0` / Ampere `0xC7C0` QMD v02/v03 |
| **GPU SMMU 页表** | **40-bit GPU VA** (1 TiB 虚拟地址空间) | `gpu_va_bit_count=40`, `big_page_size=65536 (64 KiB)` | 小页 `4 KiB` / 大页 `64 KiB`，统一映射 DMA-BUF、SASS 机器码、只读权重与静态 Arena |
| **提交模式标志位** | `flags = 0x298d01df` | `SUPPORT_TSG=1`, `SUPPORT_SYNCPOINTS=1`, `SUPPORT_USERMODE_SUBMIT=0` | `GM20B` 硬件不支持 Volta+ 才引入的 `USERD` MMIO 门铃直写（bit 30 = 0），单帧通过 **1 次 `SUBMIT_GPFIFO` ioctl** 触发整网静态 Pushbuffer；HAL 对 `sm_72`/`sm_87` (Xavier/Orin) 自动启用 `USERMODE_SUBMIT` 门铃直写 |

---

## 2. 内核设备节点与非特权访问权限核查

实测标准普通用户加入 `44(video)` 用户组后，**无需 `root` 或 `sudo`** 即可直接打开并操作全部计算、内存与硬件编解码设备节点：

| 设备节点路径 (L4T R32.7.2) | L4T R36 (Orin) 对应路径 | 主次设备号 | 属主与权限 | 核心职责 |
|---|---|---|---|---|
| `/dev/nvmap` | `/dev/nvmap` | `10, 61` | `root:video 0660` | 统一物理内存分配、句柄转 `DMA-BUF` fd、CPU `mmap` 及 Cache 维护 |
| `/dev/nvhost-ctrl-gpu` | `/dev/nvgpu/igpu0/ctrl` | `506, 2` | `root:video 0660` | GPU 特性查询 (`GET_CHARACTERISTICS`)、创建 SMMU 地址空间 (`ALLOC_AS`)、打开 `TSG` 与 `Channel` |
| `/dev/nvhost-as-gpu` | `/dev/nvgpu/igpu0/as` | `506, 1` | `root:video 0660` | GPU 40-bit 虚拟地址区间预留 (`ALLOC_SPACE`)、`DMA-BUF` 映射至固定 GPU VA (`MAP_BUFFER_EX`) |
| `/dev/nvhost-tsg-gpu` | `/dev/nvgpu/igpu0/tsg` | `506, 5` | `root:video 0660` | 时间片通道组 (`Time Slice Group`) 绑定与调度上下文共享 |
| `/dev/nvhost-gpu` | `/dev/nvgpu/igpu0/channel` | `506, 0` | `root:video 0660` | GPFIFO 环形队列分配、计算引擎对象 (`0xB1C0`) 实例化与 `SUBMIT_GPFIFO` 提交 |
| `/dev/nvhost-nvdec` | `/dev/nvhost-nvdec` (+ V4L2 M2M) | `242, 9` | `root:video 0660` | Tegra Host1x 硬件视频解码器（H.264/H.265 -> NV12 `DMA-BUF`） |
| `/dev/nvhost-vic` | `/dev/nvhost-vic` | `242, 13` | `root:video 0660` | Video Image Compositor 硬件色彩空间/缩放引擎（可选旁路） |

> **关键实测发现 1（`nvmap` 句柄即 `DMA-BUF` fd）**：在 L4T R32.7.2 (`Linux 4.9.253-tegra`) 内核中，`NVMAP_IOC_CREATE` 返回的 `handle`（自 `0x400 = 1024` 起分配）在内核内部直接绑定到当前进程描述符表的 `dma_buf` 文件描述符（亦可显式调用 `NVMAP_IOC_GET_FD` 获取独立 `DMA-BUF` fd），可直接传入 `NVGPU_AS_IOCTL_MAP_BUFFER_EX.dmabuf_fd` 建立 GPU SMMU 页表映射。
>
> **关键实测发现 2（NVDEC 设备拓扑差异）**：T210 L4T R32 内核未暴露通用 V4L2 M2M `/dev/video*` 解码节点（官方 `libv4l2_nvvideocodec.so` 实为用户态插件，底层仍通过 `/dev/nvhost-nvdec` + `/dev/nvmap` 提交 Host1x cmdbuf）；而 Xavier/Orin L4T R35/R36 同时支持 V4L2 M2M `VIDIOC_EXPBUF` 与 Host1x `DMA-BUF`。本引擎 `tegra-media-io` 将“解码帧输出契约”统一收敛为 **`Nv12DmaBufFrame`（物理驻留的 `DMA-BUF` fd + Y/UV 平面偏移与 stride）**，实现跨代零像素搬运直通 SMMU。

---

## 3. 编译与机器码工具链实况

### 3.1 开发主机（macOS `aarch64-apple-darwin`）
- **Rust 工具链**：`stable` + `nightly` 双工具链就绪，已安装：
  - `aarch64-unknown-linux-musl`：通过 Rust 内置 `rust-lld` + `+crt-static` 直接交叉链接出 **100% 纯静态 ARM64 Linux ELF**（无需本地安装 `aarch64-linux-musl-gcc` 或任何 C 交叉编译器）。
  - `nvptx64-nvidia-cuda` (`nightly`)：支持 `#![no_std]` + `#![feature(abi_ptx, asm_experimental_arch)]` 直接将纯 Rust 核函数与内联 PTX 编译为 `.version 6.5` / `.target sm_53`（或 `sm_72`/`sm_87`）PTX 汇编。
- **离线 PTX -> Cubin 汇编器 (`ptxas`)**：NVIDIA 已停止提供 macOS ARM64 原生 `ptxas`。

### 3.2 目标真机（`Tegra X1 GM20B sm_53`）
- 内置完整离线汇编/反汇编工具：`/usr/local/cuda/bin/ptxas` (`CUDA 10.2, V10.2.300`)、`/usr/local/cuda/bin/cuobjdump`、`/usr/local/cuda/bin/nvdisasm`。
- **关键兼容约束**：
  1. `CUDA 10.2` 的 `ptxas` 最高支持 **PTX ISA 6.5**（编译 `nvptx64-nvidia-cuda` 时必须显式指定 `-C target-cpu=sm_53 -C target-feature=+ptx65`，否则新版 LLVM 默认产出 `.version 7.x/8.x` 会被旧版 `ptxas` 拒绝）。
  2. **Tensor Core 硬件能力边界**：`GM20B (sm_53)` 为 Maxwell 架构，硬件尚未配备 Volta (`sm_70`/`sm_72`) 才引入的 Tensor Core 矩阵单元（支持全速 FP32 `FFMA` 与双倍吞吐 FP16x2 `HFMA2`）。因此 `rfdetr-kernels` 采用编译期 `#[cfg(target_feature = ...)]` 双路径内联 PTX 设计：
     - 在 `sm_70+`/`sm_87`（如 Tesla V100 / Jetson Orin）启用内联 PTX Tensor Core `mma.sync` 直接驱动硬件矩阵单元；
     - 在 `sm_53`（Jetson Nano / TX1）启用内联 PTX `fma.rn.f16x2` (`HFMA2`) / `fma.rn.f32` / `ld.global.nc.v4.u32` / `shfl.bfly.b32` / `rsqrt.approx.f32` 驱动 Maxwell 配对半精度与 Warp Shuffle 流水线。
  3. **全自动离线裸 SASS 提取构建流 (`crates/rfdetr-sass-pack/build.rs`)**：
     - 自动调用本地 `rustc +nightly --target nvptx64-nvidia-cuda -O` 产出 PTX；
     - 优先使用本地 `PTXAS`，若宿主机为 macOS 无本地 `ptxas` 则支持通过 `UNCUDA_PTXAS_SSH=user@jetson-host` 自动将 PTX 流式送入目标机 `ptxas -arch=sm_53 -O3 -v` 生成 ELF cubin，并在离线环境自动回退到仓库内已提取校验的 `prebuilt/sm_53/*.sass` 裸机器码包；
     - 使用 **100% 纯 Rust 编写的 Cubin ELF 解析器**（零 `objcopy` 外部依赖）直接解析 `.symtab`、`.nv.info` 与 `.text.<kernel>` 节，提取寄存器数 (`EIATTR_REGCOUNT`)、共享内存字节数、常量区参数偏移 (`0x140`) 及纯硬件 SASS 字节流，通过 `include_bytes!()` 静态编入宿主二进制。

---

## 4. 真机实测 `0xB1C0` (`MAXWELL_COMPUTE_B`) 命令流与 QMD v01.07 规范

通过对真机提交流程的完整验证，`GM20B` 在零 `libcuda.so` 下的最小硬件状态机如下：

1. **SMMU 40-bit GPU VA 分区规划**：
   - `0x01_0000_0000 .. 0x01_4000_0000` (`4 KiB` 页)：GPFIFO 环形队列、静态 Pushbuffer、硬件完成信号量页 (`Semaphore`) 与错误通知区 (`Error Notifier`)。
   - `0x0e_0000_0000 .. 0x0e_1000_0000` (`64 KiB` 大页)：**Shader Program Region**（所有剥离 ELF 后的裸 SASS 机器码按 256B 对齐连续驻留，`SET_PROGRAM_REGION_A=0x0e, B=0x00000000`，QMD `program_offset` 填写距该基址的 32-bit 字节偏移）。
   - `0x0f_0000_0000 .. 0x0f_8000_0000` (`64 KiB` 大页 / `4 KiB` 页)：
     - Constant Buffer `c[0x0]` 池（`+0x08..0x14` 存放 `blockDim.{x,y,z}`，`+0x14..0x20` 存放 `gridDim.{x,y,z}`，`+0x20` 存放本地栈顶，`+0x140..` 直接原样存放 Rust `#[repr(C)]` 核函数参数结构体！）；
     - 256-byte 对齐的静态 **QMD v01.07** 描述符数组；
     - 只读扁平化 RF-DETR 权重区、静态特征图 Arena、NV12 视频帧 `DMA-BUF` 映射槽位及尾层无 NMS Top-K 共享输出区。
2. **QMD v01.07 核心字布局（48 × `u32` = 192 Bytes，256B 对齐）**：
   - `qmd[6] = 0x0000_043f`（`qmd_group_id = 0x3f` + L1 纹理头缓存失效标志）
   - `qmd[7] = 0x3c00_0000`（启动前自动失效 Shader Data / Constant / Texture 缓存）
   - `qmd[8] = program_offset`（裸 SASS 相对于 `0x0e_0000_0000` 的字节偏移，256B 对齐）
   - `qmd[11] = 0x4401_0000`（L1 配置与调用栈上限）
   - `qmd[12] = grid_x`，`qmd[13] = (grid_y & 0xffff) | (grid_z << 16)`
   - `qmd[18] = 0x0017 | (block_x << 16)`（低 8 位 `0x17` = **QMD Major 1, Minor 7**；高 16 位 `CTA_THREAD_DIMENSION0`）
   - `qmd[19] = (block_y & 0xffff) | (block_z << 16)`
   - `qmd[20] = cbank_valid_mask | (shared_mem_bytes ...)`（`bit 0` 置位启用 `c[0x0]`）
   - `qmd[23] = release0_va_lo`，`qmd[24] = 0x8000_0000 | release0_va_hi`，`qmd[25] = release0_payload`（核函数所有 CTA 执行完毕并刷穿 L2 后由 GPU 硬件自动写入该 32-bit 信号量！）
   - `qmd[29] = cbank0_va_lo`，`qmd[30] = (cbank0_va_hi & 0xff) | 0x4000 | ((cbank0_size_aligned >> 4) << 19)`
   - `qmd[46] = (reg_count << 24) | 0x0680`，`qmd[47] = 0x4000_2000 | (barrier_count << ...)`
3. **单帧单次 Kickoff 链式多核同步原语**：
   - 在同一条静态 Pushbuffer 中，前序算子 `QMD_i` 通过 `SEND_PCAS_A (qmd_va >> 8)` + `SEND_SIGNALING_PCAS_B (0x3)` 发射，并由硬件 `RELEASE0` 在完成时向同步字 `sync_va` 写入序号 `seq_i`；
   - 紧接着在同一 Pushbuffer 内插入 Host PFIFO 硬件信号量等待指令 `0x2004_0004 (sync_va_hi, sync_va_lo, seq_i, 0x0000_0004)` (`SEMAPHORE_ACQUIRE`) 与 `INVALIDATE_SHADER_CACHES (0x2001_25a6, 0x0000_1001)`，由 GPU 前端命令处理器在硅片内部原地阻塞等待前序算子完成，随即自动发射下一层 `QMD_{i+1}`——**全程 CPU 零介入、零多次 ioctl 往返**。
