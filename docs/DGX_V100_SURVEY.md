# Discrete Data-Center dGPU (`Tesla V100 sm_70`) Kernel UAPI & `/raid` Container Guide

> **Verification Policy**: Every kernel `ioctl` number, struct size, RM object class, UVM mapping attribute, `c[0x0]` parameter offset (`+0x160`), and **Volta QMD v02.02** bitfield documented below was captured and verified directly against **NVIDIA UNIX Kernel Module `530.41.03`** on a **4× Tesla V100-DGXS-16GB (`GV100`, `sm_70`)** server inside a `/raid`-backed NVIDIA Docker container.

---

## 1. Tegra (`nvmap` + `nvgpu`) vs. Discrete dGPU (`nvidia.ko` RM + `nvidia-uvm.ko`) UAPI

`crates/tegra-nvgpu-hal` automatically detects the active Linux kernel GPU interface at runtime (`DeviceNodeTopology`) with **zero `libcuda.so` and zero `libc`**:

| Subsystem | Embedded Tegra SoC (`Jetson Nano GM20B sm_53`) | Discrete PCIe / NVLink dGPU (`Tesla V100 GV100 sm_70`) |
|---|---|---|
| **Host Target & Syscall ABI** | `aarch64-unknown-linux-musl` (`svc #0` + ARMv8 NEON `fcvtn`) | `x86_64-unknown-linux-musl` (`syscall` + `mfence` + AVX2/`F16C` `vcvtps2ph`) |
| **Device Nodes** | `/dev/nvmap`, `/dev/nvhost-{ctrl,as,tsg,}-gpu` (or `/dev/nvgpu/igpu0/*`) | `/dev/nvidiactl`, `/dev/nvidia<N>`, `/dev/nvidia-uvm` |
| **Physical Memory Allocator** | `NVMAP_IOC_CREATE` + `NVMAP_IOC_ALLOC` (Unified LPDDR4 DRAM + `DMA-BUF`) | `NV_ESC_RM_VID_HEAP_CONTROL (0x4a)` (`184B` `NVOS32`: 900 GB/s HBM2 `VIDMEM` via BAR1 + PCIe-coherent `SYSMEM`) |
| **GPU Virtual Address Space** | 40-bit SMMU (`NVGPU_GPU_IOCTL_ALLOC_AS` + `MAP_BUFFER_EX`) | 49-bit Volta GMMU (`FERMI_VASPACE_A = 0x90F1` + `UVM_CREATE_EXTERNAL_RANGE (73)` + `UVM_MAP_EXTERNAL_ALLOCATION (33)`) |
| **Channel & Compute Classes** | `TSG` + `0xB06F` GPFIFO + `MAXWELL_COMPUTE_B (0xB1C0)` | `KEPLER_CHANNEL_GROUP_A (0xA06C)` + `VOLTA_CHANNEL_GPFIFO_A (0xC36F)` + `VOLTA_COMPUTE_A (0xC3C0)` |
| **Constant Bank `c[0x0]` Params** | `+0x140` (`320` bytes) | **`+0x160` (`352` bytes)** (`+0x18` SMEM window, `+0x20` LMEM window) |
| **QMD Format & Launch Path** | **QMD v01.07** via `SEND_PCAS_A (0x02B4)` + `SEND_SIGNALING_PCAS_B (0x02BC)` | **Inline QMD v02.02** (`67` words) streamed directly from Pushbuffer via `0x0318..0x041C` (`0x2042_20c6`) |
| **Inter-QMD Hardware Barrier** | `QMD.RELEASE0` -> `PFIFO SEMAPHORED = 0x0004` | `QMD.RELEASE0` -> `NVC36F_SEMAPHORED = 0x1001` (`OPERATION_ACQUIRE \| ACQUIRE_SWITCH_ENABLED`, exact 32-bit equality) |
| **Steady-State Submission** | 1 `NVGPU_IOCTL_CHANNEL_SUBMIT_GPFIFO` syscall/frame | **0 syscalls/frame** (`USERD.GPPut` @ `+0x8c` + `VOLTA_USERMODE_A (0xC361)` BAR0 MMIO Doorbell @ `+0x90`) |

---

## 2. Silicon-Verified Volta (`GV100 sm_70`, `0xC3C0`) Hardware Details

1. **40-bit GPFIFO Pushbuffer Window (`VOLTA_UVA_ARENA_BASE = 0x02_0000_0000`)**:
   - In `clc36f.h`, `NVC36F_GP_ENTRY1_GET_HI` is 8 bits (`[7:0]`), meaning GPFIFO Pushbuffer VAs must reside below `1 TiB` (`< 0x0100_0000_0000`), even though Volta shader global loads (`LDG.E`) address the full 49-bit UVA space.
   - `DgpuRmUvmDriver` reserves a contiguous `2 GiB` (`2 MiB`-aligned) aperture at `0x0000_0002_0000_0000` mapped identically (`cpu_ptr == gpu_va`) on both CPU and GPU.
2. **256 MiB BAR1 Aperture & Coherent Spill Policy**:
   - `Tesla V100-DGXS-16GB` exposes a `256 MiB` PCIe BAR1 aperture (`~253 MiB` free on idle GPUs).
   - Because Uncuda's streaming QKV fusion + `AVX2/F16C` `f16` tile packing + liveness-reused `Arena` compress even the largest `rf-detr-seg-large` (`504×504`, `126×126` mask) model to `~129 MiB` (`63.91 MiB` weights + `65.18 MiB` arena; `154.00 MiB` total RM+UVM), **100% of bare-SASS instructions, packed weights, and activation arenas across all 8 models fit inside BAR1-mapped HBM2 `VIDMEM`**, with a `192 MiB` automatic safety cap (plus automatic runtime fallback) that spills any excess allocation seamlessly to PCIe-coherent `SYSMEM`.
   - Before advancing `USERD.GPPut` (`+0x208c` inside the `GPFIFO+USERD` `VIDMEM` slab) and ringing `NVC361_NOTIFY_CHANNEL_PENDING` (`+0x90`), the driver performs a synchronous `read_volatile` across BAR1 + `mfence` (`uvm_volta_host.c` ordering invariant) so all CPU write-combining buffers drain to HBM2 prior to kickoff.
3. **Volta `QMD v02.02` Bit-Exact Layout (`encode_qmd_v02_02`)**:
   - `qmd[4] = 0x0000_047f` (`qmd_group_id = 0x3f`, `sm_global_caching_enable = 1`, `release_enable0 = 1`)
   - `qmd[5] = 0x3c00_0000` (pre-launch L1 texture/shader data/constant cache invalidation)
   - `qmd[11] = 0x4401_0000` (`L1_CONFIGURATION` + `CALL_LIMIT_NO_LIMIT` + `SAMPLER_INDEX_VIA_HEADER`)
   - `qmd[12..14] = [grid.x, grid.y & 0xffff, grid.z & 0xffff]`
   - `qmd[17] = (25 << 25) | (smem_cfg << 18) | smem_aligned_256` (`25` = `96 KiB` Volta max SMEM config)
   - `qmd[18] = 0x0000_0022 | (block.x << 16)` (`0x22` = **QMD Major 2, Minor 2**)
   - `qmd[19] = block.y | (block.z << 16)`
   - `qmd[20] = cb_valid_mask | (reg_alloc << 8) | (smem_cfg << 17)`
   - `qmd[23..25] = [rel_va_lo, 0x8000_0000 | rel_va_hi17, rel_payload]`
   - `qmd[29] = barrier_count.max(1) << 27`, `qmd[30] = 0x0000_0000` (`shader_local_memory_crs_size = 0`: all 18 bare-SASS kernels are zero-stack leaf kernels without `CALL`/`RET`, eliminating `libcuda.so`'s `250 MiB` 80-SM CRS HBM2 reservation while satisfying `SKEDCHECK05_LOCAL_MEMORY_TOTAL_SIZE`), `qmd[31] = 0x7000_0000` (`sm_70` BCD)
   - `qmd[32..33] = c[0x0]` (`49-bit` VA, `1 << 18` invalidate, `(size_aligned >> 4) << 19`), `qmd[36..37] = c[0x2]`
   - `qmd[48..49] = [program_gpu_va as u32, (program_gpu_va >> 32) as u32 & 0x1_ffff]`
4. **Volta `0xC3C0` Channel Initialization & `UVM_REGISTER_CHANNEL` Requirements**:
   - `UVM_REGISTER_CHANNEL (27)` requires a `128 MiB` (`0x0800_0000`) channel VA reservation on 80-SM GV100 for GR context-switch/preemption buffers, and `NVA06C_CTRL_CMD_GPFIFO_SCHEDULE (0xa06c0101)` uses the 2-byte `NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS { bEnable: 1, bSkipSubmit: 0 }` struct.
   - `VOLTA_COMPUTE_A (0xC3C0)` sets `SetCircularBuffer` (`0x0200..0x0208`: `[cb_va_hi, cb_va_lo, active_tpcs * 0x10000]`, `0x0028_0000` bytes for `40` active TPCs = 80 SMs on V100), `SetShaderLocalMemoryA/B` (`0x0790..0x0794`), and `SetShaderLocalMemoryNonThrottledA/B/C` (`0x02E4..0x02EC`: `[0, 0x0001_0000, 40]`).
5. **Volta Independent Thread Scheduling (`ITS`) Intra-Warp Fence**:
   - In `two_stage_topk_gather_kernel`, explicit `bar.warp.sync 0xffffffff;` (`ptx::bar_warp_sync()`) synchronizes lane 0's shared-memory winner write-back across all 32 warp lanes on `sm_70+` before iteration `k + 1`.

---

## 3. Embedded Volta `sm_70` Bare-SASS Kernel Manifest (`0 B` Stack Frame Across All 18 Kernels)

All 18 `#![no_std]` Rust + inline PTX kernels compile to stripped Volta `sm_70` bare SASS (`crates/rfdetr-sass-pack/prebuilt/sm_70/`) with **zero local stack frame and zero register spills**:

| Kernel ID | Function Name | Regs | Shared Mem | Barriers | `c[0x0]` Param Offset / Size | Stack / Spills |
|---|---|---:|---:|---:|---:|---:|
| `0` | `saxpy_fma_kernel` | `12` | `0 B` | `0` | `+0x160` (`32 B`) | `0 B` |
| `1` | `nv12_patch_embed_kernel` | `40` | `0 B` | `0` | `+0x160` (`80 B`) | `0 B` |
| `2` | `rgb_resize_norm_im2col_kernel` | `32` | `0 B` | `0` | `+0x160` (`40 B`) | `0 B` |
| `3` | `dinov2_embed_win_assemble_kernel` | `19` | `0 B` | `0` | `+0x160` (`48 B`) | `0 B` |
| `4` | `dinov2_stage_unwindow_ln_cat_kernel` | `23` | `0 B` | `0` | `+0x160` (`64 B`) | `0 B` |
| `5` | `dinov2_layernorm_kernel` | `23` | `0 B` | `0` | `+0x160` (`56 B`) | `0 B` |
| `6` | `dinov2_gemm_f32_kernel` | `96` | `9,216 B` | `1` | `+0x160` (`64 B`) | `0 B` |
| `7` | `conv3x3_nhwc_f32_kernel` | `95` | `9,216 B` | `1` | `+0x160` (`48 B`) | `0 B` |
| `8` | `dinov2_flash_attn_kernel` | `103` | `18,432 B` | `1` | `+0x160` (`56 B`) | `0 B` |
| `9` | `elementwise_add_kernel` | `12` | `0 B` | `0` | `+0x160` (`32 B`) | `0 B` |
| `10` | `two_stage_topk_gather_kernel` | `22` | `13,824 B` | `1` | `+0x160` (`56 B`) | `0 B` |
| `11` | `two_stage_refpoint_sine_kernel` | `26` | `0 B` | `0` | `+0x160` (`48 B`) | `0 B` |
| `12` | `ms_deform_attn_sampling_kernel` | `30` | `0 B` | `0` | `+0x160` (`72 B`) | `0 B` |
| `13` | `ms_deform_ca_fused_kernel` | `31` | `0 B` | `0` | `+0x160` (`64 B`) | `0 B` |
| `14` | `topk_decode_postproc_kernel` | `40` | `9,216 B` | `1` | `+0x160` (`56 B`) | `0 B` |
| `15` | `bilinear_upsample_nhwc_kernel` | `29` | `0 B` | `0` | `+0x160` (`48 B`) | `0 B` |
| `16` | `depthwise_conv3x3_nhwc_kernel` | `34` | `0 B` | `0` | `+0x160` (`48 B`) | `0 B` |
| `17` | `seg_mask_logits_kernel` | `56` | `9,216 B` | `1` | `+0x160` (`48 B`) | `0 B` |

---

## 4. `/raid`-Backed NVIDIA Docker Container Setup & Reproduction

On legacy host OSes (e.g., Ubuntu 18.04 with constrained `/` root partitions), bind-mount **all** project files, `.rfdw` weights, Rust/Python toolchains, Cargo build caches, and `/tmp` directories exclusively under `/raid`:

```bash
# 1. Offline cross-build of the 1.0 MiB static x86_64-unknown-linux-musl binary (no CUDA SDK needed locally!)
rustup target add x86_64-unknown-linux-musl
UNCUDA_SM_ARCH=sm_70 cargo build --release --target x86_64-unknown-linux-musl -p uncuda

# 2. Provision the persistent /raid-mapped NVIDIA Docker container (0 bytes consumed on host /)
UNCUDA_RAID_DIR=/raid/uncuda \
UNCUDA_CONTAINER_NAME=uncuda-dgx-v100 \
UNCUDA_DOCKER_IMAGE=nvidia/cuda:12.1.1-devel-ubuntu22.04 \
  ./scripts/dgx_docker_setup.sh user@dgx-host

# 3. Sync source, build inside container, audit 0-dependency static ELF, and verify all 8 RF-DETR & Seg models (Nano..Large)
UNCUDA_RAID_DIR=/raid/uncuda \
UNCUDA_CONTAINER_NAME=uncuda-dgx-v100 \
UNCUDA_GPU_INDEX=0 \
  ./scripts/deploy_and_verify_dgx.sh user@dgx-host
```

---

## 5. Live Tesla V100-DGXS-16GB (`GV100 sm_70`) Silicon Benchmarks

All measurements below were captured sequentially on an idle **Tesla V100-DGXS-16GB (`GV100`, `sm_70`, 80 SMs, `15.77 GiB` HBM2, Driver `530.41.03`)** inside the `/raid`-backed NVIDIA Docker container (`x86_64-unknown-linux-musl` `1,002 KiB` static ELF running under `env -i` with **0 dynamic libraries**):

### 5.1 Hardware Micro-Probes (`probe`, `single`, `saxpy`)
- **`probe`**: `gv100 (arch=0x140, rev=0xa1)`, `sm_70 (spa=0x700)`, `compute_class=0xc3c0`, `gpfifo_class=0xc36f`, `6 GPC x 7 TPC (40 active TPCs / 80 SMs)`, `HBM2=15.77 GiB`, `Channel Init OK (HW report semaphore=1, mode=UsermodeDoorbell)`.
- **`single`** (`saxpy_fma_kernel`, 4,096 FP32 elements, 1 inline QMD v02.02 + 0-syscall `USERD` MMIO Doorbell): **`38.4 us`**, `Max Abs Error = 0.00000000e0`.
- **`saxpy`** (2 hardware-chained inline QMDs in 1 static Pushbuffer, `155` words): **`42.3 us`** steady-state, `Max Abs Error = 0.00000000e0`.

### 5.2 `Uncuda` vs. Official NVIDIA `CUDA 12.1 + cuBLAS 12 + cuDNN 9.1.0` on Tesla V100

| Model & Inference Stack | Binary & Runtime Dependencies | Steady-State Latency (`20` runs)<br>`min` / **`p50`** / **`mean`** / `max` | Throughput | **Host Process `VmRSS`**<br>*(`RssAnon` / `RssFile`)* | **Total Live GPU Memory** | Cold-Start Setup | `Top-0` / `Top-1`<br>PyTorch `IoU` |
|---|---|---|---|---|---|---|---|
| **`rf-detr-nano` — `Uncuda` (`sm_70`)**<br>*158 inline QMDs, 0-syscall `USERD` Doorbell* | **`1,002 KiB`** static musl ELF<br>(**`0`** `.so` libraries) | `8.49` / **`9.24`** / **`9.08`** / `9.30 ms`<br>*(`PTIMER = 8.85 ms`; `DINOv2 = 4.19 ms`)* | **`110.18 FPS`** | **`9.86 MiB`** (**`1.0×`**)<br>*(`0.98` / `8.88 MiB`)* | **`90.00 MiB`**<br>*(total RM+UVM)* | **`103.5 ms`** | **`0.999772`**<br>**`0.999777`** |
| **`rf-detr-nano` — Official `CUDA 12.1`**<br>*(`cuBLAS 12` + `cuDNN 9.1.0`, Fused QKV)* | `297 KiB` ELF + **`>1.5 GiB`**<br>`libcudart` / `libcublasLt` / `libcudnn` | `8.43` / **`8.47`** / **`8.57`** / `9.20 ms`<br>*(`DINOv2 = 5.27 ms`, `1.26×` slower)* | `116.68 FPS` | **`2,082.62 MiB`** (**`211.2×`**)<br>*(`1,583.92` / `486.70 MiB`)* | `167.62 MiB` explicit<br>+ `~300 MiB` ctx | `2,213.9 ms`<br>*(`21.4×` slower)* | `0.999993`<br>`0.999998` |
| **`rf-detr-nano` — Official `CUDA 12.1`**<br>*(`cuBLAS 12` + `cuDNN 9.1.0`, Standard 3×QKV)* | `297 KiB` ELF + **`>1.5 GiB`**<br>`libcudart` / `libcublasLt` / `libcudnn` | `8.78` / **`8.82`** / **`8.94`** / `9.59 ms` | `111.92 FPS` | **`2,080.61 MiB`** (**`211.0×`**)<br>*(`1,586.20` / `482.41 MiB`)* | `147.32 MiB` explicit<br>+ `~300 MiB` ctx | `4,187.6 ms`<br>*(`40.5×` slower)* | `0.999993`<br>`0.999998` |
| **`rf-detr-small` — `Uncuda` (`sm_70`)**<br>*175 inline QMDs, 0-syscall `USERD` Doorbell* | **`1,002 KiB`** static musl ELF<br>(**`0`** `.so` libraries) | **`10.46`** / **`10.48`** / **`10.48`** / **`10.52 ms`** | **`95.41 FPS`**<br>*(Fastest: **`1.08×`**)* | **`9.86 MiB`** (**`1.0×`**)<br>*(`0.98` / `8.88 MiB`)* | **`100.00 MiB`**<br>*(total RM+UVM)* | **`194.2 ms`** | **`0.999480`**<br>**`0.997210`** |
| **`rf-detr-small` — Official `CUDA 12.1`**<br>*(`cuBLAS 12` + `cuDNN 9.1.0`, Fused QKV)* | `297 KiB` ELF + **`>1.5 GiB`**<br>`libcudart` / `libcublasLt` / `libcudnn` | `10.84` / `11.23` / `11.31` / `12.07 ms` | `88.42 FPS` | **`2,082.47 MiB`** (**`211.2×`**) | `212.19 MiB` explicit<br>+ `~300 MiB` ctx | `2,281.6 ms`<br>*(`11.7×` slower)* | `1.000000`<br>`0.999998` |
| **`rf-detr-medium` — `Uncuda` (`sm_70`)**<br>*192 inline QMDs, 0-syscall `USERD` Doorbell* | **`1,002 KiB`** static musl ELF<br>(**`0`** `.so` libraries) | **`11.91`** / **`11.94`** / **`11.94`** / **`11.99 ms`**<br>*(`PTIMER = 12.40 ms`; `DINOv2 = 6.32 ms`)* | **`83.76 FPS`**<br>*(Fastest: **`1.18×`**)* | **`9.88 MiB`** (**`1.0×`**)<br>*(`1.00` / `8.88 MiB`)* | **`108.00 MiB`**<br>*(total RM+UVM)* | **`106.7 ms`** | **`0.999793`**<br>**`0.998488`** |
| **`rf-detr-medium` — Official `CUDA 12.1`**<br>*(`cuBLAS 12` + `cuDNN 9.1.0`, Fused QKV)* | `297 KiB` ELF + **`>1.5 GiB`**<br>`libcudart` / `libcublasLt` / `libcudnn` | `13.85` / `13.98` / `14.05` / `14.29 ms`<br>*(`DINOv2 = 9.65 ms`, `1.53×` slower)* | `71.16 FPS` | **`2,082.28 MiB`** (**`210.8×`**)<br>*(`1,583.55` / `486.73 MiB`)* | `245.94 MiB` explicit<br>+ `~300 MiB` ctx | `2,433.3 ms`<br>*(`22.8×` slower)* | `1.000000`<br>`0.999998` |
| **`rf-detr-medium` — Official `CUDA 12.1`**<br>*(`cuBLAS 12` + `cuDNN 9.1.0`, Standard 3×QKV)* | `297 KiB` ELF + **`>1.5 GiB`**<br>`libcudart` / `libcublasLt` / `libcudnn` | `14.10` / `14.17` / `14.17` / `14.27 ms`<br>*(`DINOv2 = 9.94 ms`, `1.57×` slower)* | `70.56 FPS` | **`2,083.36 MiB`** (**`210.9×`**)<br>*(`1,584.68` / `486.68 MiB`)* | `225.64 MiB` explicit<br>+ `~300 MiB` ctx | `2,244.0 ms`<br>*(`21.0×` slower)* | `1.000000`<br>`0.999998` |
| **`rf-detr-large` — `Uncuda` (`sm_70`)**<br>*192 inline QMDs, 0-syscall `USERD` Doorbell* | **`1,002 KiB`** static musl ELF<br>(**`0`** `.so` libraries) | **`16.64`** / **`16.68`** / **`16.68`** / **`16.77 ms`**<br>*(`PTIMER = 16.96 ms`; `DINOv2 = 10.45 ms`)* | **`59.94 FPS`**<br>*(Fastest: **`1.23×`**)* | **`9.88 MiB`** (**`1.0×`**)<br>*(`1.00` / `8.88 MiB`)* | **`120.00 MiB`**<br>*(total RM+UVM)* | **`122.5 ms`** | **`0.999430`**<br>**`0.997381`** |
| **`rf-detr-large` — Official `CUDA 12.1`**<br>*(`cuBLAS 12` + `cuDNN 9.1.0`, Fused QKV)* | `297 KiB` ELF + **`>1.5 GiB`**<br>`libcudart` / `libcublasLt` / `libcudnn` | `20.34` / `20.42` / `20.45` / `20.80 ms`<br>*(`DINOv2 = 15.77 ms`, `1.51×` slower)* | `48.90 FPS` | **`2,083.01 MiB`** (**`210.8×`**)<br>*(`1,584.34` / `486.66 MiB`)* | `325.50 MiB` explicit<br>+ `~300 MiB` ctx | `2,342.5 ms`<br>*(`19.1×` slower)* | `0.999887`<br>`0.999569` |
| **`rf-detr-large` — Official `CUDA 12.1`**<br>*(`cuBLAS 12` + `cuDNN 9.1.0`, Standard 3×QKV)* | `297 KiB` ELF + **`>1.5 GiB`**<br>`libcudart` / `libcublasLt` / `libcudnn` | `20.81` / `20.84` / `20.84` / `20.86 ms`<br>*(`DINOv2 = 16.19 ms`, `1.55×` slower)* | `47.98 FPS` | **`2,079.30 MiB`** (**`210.5×`**)<br>*(`1,580.58` / `486.71 MiB`)* | `305.20 MiB` explicit<br>+ `~300 MiB` ctx | `2,203.9 ms`<br>*(`18.0×` slower)* | `0.999887`<br>`0.999569` |

> **Scaling Trend (`Nano 384²` -> `Small 512²` -> `Medium 576²` -> `Large 704²`)**: As ViT sequence length scales from `580` -> `1,028` -> `1,300` -> `1,940` tokens, `cuBLAS` FP32 SGEMM + materialized `[B, H, S, S]` attention traffic grows steeply (`DINOv2`: `5.27 -> 9.65 -> 15.77 ms`), whereas `Uncuda`'s paired-FP16 `HFMA2` + `BR=64 × BC=16` `f16`-SMEM FlashAttention-2 + single static `USERD` MMIO Doorbell widens its end-to-end speedup monotonically from `0.94×` (`Nano`) -> **`1.08×`** (`Small`) -> **`1.18×`** (`Medium`) -> **`1.23×`** (`Large`, **`1.25×`** vs. Standard 3×QKV; **`1.51×`** faster on DINOv2) while keeping host `VmRSS` **`211×` smaller** (`9.88 MiB` vs. `2,083.0 MiB`).

### 5.3 Full 8-Model `RF-DETR` & `RF-DETR-Seg` (`Nano`..`Large`) Zoo on Tesla V100 (`GV100 sm_70`)

| Model Variant | Resolution & Architecture | Inline Static Pushbuffer | Packed Weights + Arena | **Total Live RM+UVM Mem** | Host `VmRSS` (`RssAnon`) | Steady-State Latency (`min` / **`p50`** / **`mean`**) | PyTorch FP32 Golden Parity (`Top-0` / `Top-1`) |
|---|---|---|---|---|---|---|---|
| **`rf-detr-nano`** | `384×384` (`patch=16, win=2`)<br>`12L` Enc · `2L` Dec · `300` Q | `158` QMDs (`45.21 KiB`) | `52.07` + `10.17 MiB` | **`90.00 MiB`** | **`9.86 MiB`** (`0.98 MiB`) | `8.49` / **`9.24`** / **`9.08 ms`** (**`110.18 FPS`**) | Box IoU: **`0.9998`** / **`0.9998`** |
| **`rf-detr-small`** | `512×512` (`patch=16, win=2`)<br>`12L` Enc · `3L` Dec · `300` Q | `175` QMDs (`50.06 KiB`) | `55.56` + `18.05 MiB` | **`100.00 MiB`** | **`9.86 MiB`** (`0.98 MiB`) | `10.46` / **`10.48`** / **`10.48 ms`** (**`95.41 FPS`**) | Box IoU: **`0.9995`** / **`0.9972`** |
| **`rf-detr-medium`** | `576×576` (`patch=16, win=2`)<br>`12L` Enc · `4L` Dec · `300` Q | `192` QMDs (`54.91 KiB`) | `58.79` + `22.83 MiB` | **`108.00 MiB`** | **`9.88 MiB`** (`1.00 MiB`) | `11.91` / **`11.94`** / **`11.94 ms`** (**`83.76 FPS`**) | Box IoU: **`0.9998`** / **`0.9985`** |
| **`rf-detr-large`** | `704×704` (`patch=16, win=2`)<br>`12L` Enc · `4L` Dec · `300` Q | `192` QMDs (`54.91 KiB`) | `59.73` + `34.08 MiB` | **`120.00 MiB`** | **`9.88 MiB`** (`1.00 MiB`) | `16.64` / **`16.68`** / **`16.68 ms`** (**`59.94 FPS`**) | Box IoU: **`0.9994`** / **`0.9974`** |
| **`rf-detr-seg-nano`** | `312×312` (`patch=12, win=1`)<br>`4L` Dec · `4B` Seg (`78×78` mask) | `211` QMDs (`60.33 KiB`) | `59.25` + `25.25 MiB` | **`110.00 MiB`** | **`9.89 MiB`** (`1.00 MiB`) | `9.77` / **`9.80`** / **`9.80 ms`** (**`102.07 FPS`**) | Box IoU: **`0.9989`** / **`0.9863`**<br>Mask IoU: **`0.9990`** / **`0.9830`** (`99.99%` px) |
| **`rf-detr-seg-small`** | `384×384` (`patch=12, win=2`)<br>`4L` Dec · `4B` Seg (`96×96` mask) | `211` QMDs (`60.33 KiB`) | `59.75` + `37.66 MiB` | **`122.00 MiB`** | **`9.89 MiB`** (`1.01 MiB`) | `10.81` / **`10.87`** / **`10.87 ms`** (**`92.03 FPS`**) | Box IoU: **`0.9991`** / **`0.9961`**<br>Mask IoU: **`0.9996`** / **`0.9964`** (`99.996%` px) |
| **`rf-detr-seg-medium`** | `432×432` (`patch=12, win=2`)<br>`5L` Dec · `5B` Seg (`108×108` mask) | `231` QMDs (`66.03 KiB`) | `63.22` + `48.50 MiB` | **`138.00 MiB`** | **`9.91 MiB`** (`1.03 MiB`) | `12.97` / **`13.04`** / **`13.04 ms`** (**`76.69 FPS`**) | Box IoU: **`0.9981`** / **`0.9898`**<br>Mask IoU: **`0.9992`** / **`0.9853`** (`99.99%` px) |
| **`rf-detr-seg-large`** | `504×504` (`patch=12, win=2`)<br>`5L` Dec · `5B` Seg (`126×126` mask) | `231` QMDs (`66.03 KiB`) | `63.91` + `65.18 MiB` | **`154.00 MiB`** | **`9.91 MiB`** (`1.03 MiB`) | `17.09` / **`17.10`** / **`17.10 ms`** (**`58.49 FPS`**) | Box IoU: **`0.9995`** / **`0.9807`**<br>Mask IoU: **`0.9994`** / **`0.9805`** (`99.994%` px) |

### 5.4 Hardware `PTIMER` 7-Stage Silicon Breakdown on Tesla V100 (`ms`)

| Model Variant | `1.Stem` | `2.DINOv2_Backbone` | `3.Projector_C2f` | `4.TwoStage_Init` | `5.Deform_Decoder` | `6.Head_TopK` | `7.Seg_Mask_Head` | **`PTIMER` Total** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`rf-detr-nano`** | `0.169` | `4.189` *(47.3%)* | `1.373` | `0.931` | `0.990` *(2L)* | `1.201` | — | **`8.85 ms`** |
| **`rf-detr-small`** | `0.173` | `5.553` *(51.6%)* | `1.274` | `1.221` | `1.417` *(3L)* | `1.123` | — | **`10.76 ms`** |
| **`rf-detr-medium`** | `0.179` | `6.316` *(50.9%)* | `1.328` | `1.461` | `1.952` *(4L)* | `1.161` | — | **`12.40 ms`** |
| **`rf-detr-large`** | `0.203` | `10.452` *(61.6%)* | `1.358` | `1.912` | `1.897` *(4L)* | `1.135` | — | **`16.96 ms`** |
| **`rf-detr-seg-nano`** | `0.144` | `4.929` *(48.3%)* | `1.328` | `0.521` | `1.739` *(4L, 100Q)* | `0.811` | `0.732` *(19 QMDs, 7.2%)* | **`10.20 ms`** |
| **`rf-detr-seg-small`** | `0.154` | `5.583` *(49.8%)* | `1.297` | `0.620` | `1.737` *(4L, 100Q)* | `0.883` | `0.939` *(19 QMDs, 8.4%)* | **`11.21 ms`** |
| **`rf-detr-seg-medium`** | `0.157` | `6.325` *(47.4%)* | `1.330` | `1.081` | `2.263` *(5L, 200Q)* | `0.868` | `1.332` *(22 QMDs, 10.0%)* | **`13.36 ms`** |
| **`rf-detr-seg-large`** | `0.172` | `9.768` *(56.0%)* | `1.380` | `1.320` | `2.328` *(5L, 200Q)* | `0.803` | `1.678` *(22 QMDs, 9.6%)* | **`17.45 ms`** |
