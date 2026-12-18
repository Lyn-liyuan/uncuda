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
   - Because Uncuda's streaming QKV fusion + `AVX2/F16C` `f16` tile packing + liveness-reused `Arena` compress even the largest `rf-detr-seg-medium` model to `~112 MiB` (`63.2 MiB` weights + `48.5 MiB` arena), **100% of bare-SASS instructions, packed weights, and activation arenas fit inside BAR1-mapped HBM2 `VIDMEM`**, with a `192 MiB` automatic safety cap that spills any excess allocation seamlessly to PCIe-coherent `SYSMEM`.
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
   - `qmd[29] = barrier_count.max(1) << 27`, `qmd[30] = 0x0000_0640` (`CRS`), `qmd[31] = 0x7000_0000` (`sm_70` BCD)
   - `qmd[32..33] = c[0x0]` (`49-bit` VA, `1 << 18` invalidate, `(size_aligned >> 4) << 19`), `qmd[36..37] = c[0x2]`
   - `qmd[48..49] = [program_gpu_va as u32, (program_gpu_va >> 32) as u32 & 0x1_ffff]`
4. **Volta Independent Thread Scheduling (`ITS`) Intra-Warp Fence**:
   - In `two_stage_topk_gather_kernel`, explicit `bar.warp.sync 0xffffffff;` (`ptx::bar_warp_sync()`) synchronizes lane 0's shared-memory winner write-back across all 32 warp lanes on `sm_70+` before iteration `k + 1`.

---

## 3. Embedded Volta `sm_70` Bare-SASS Kernel Manifest (`0 B` Stack Frame Across All 18 Kernels)

All 18 `#![no_std]` Rust + inline PTX kernels compile to stripped Volta `sm_70` bare SASS (`crates/rfdetr-sass-pack/prebuilt/sm_70/`) with **zero local stack frame and zero register spills**:

| Kernel ID | Function Name | Regs | Shared Mem | Barriers | `c[0x0]` Param Offset / Size | Stack / Spills |
|---|---|---:|---:|---:|---:|---:|
| `0` | `saxpy_fma_kernel` | `12` | `0 B` | `0` | `+0x160` (`32 B`) | `0 B` |
| `1` | `nv12_patch_embed_kernel` | `32` | `0 B` | `0` | `+0x160` (`80 B`) | `0 B` |
| `2` | `rgb_resize_norm_im2col_kernel` | `29` | `0 B` | `0` | `+0x160` (`40 B`) | `0 B` |
| `3` | `dinov2_embed_win_assemble_kernel` | `26` | `0 B` | `0` | `+0x160` (`48 B`) | `0 B` |
| `4` | `dinov2_stage_unwindow_ln_cat_kernel` | `24` | `0 B` | `0` | `+0x160` (`64 B`) | `0 B` |
| `5` | `dinov2_layernorm_kernel` | `23` | `0 B` | `0` | `+0x160` (`56 B`) | `0 B` |
| `6` | `dinov2_gemm_f32_kernel` | `96` | `9,216 B` | `1` | `+0x160` (`64 B`) | `0 B` |
| `7` | `conv3x3_nhwc_f32_kernel` | `96` | `9,216 B` | `1` | `+0x160` (`48 B`) | `0 B` |
| `8` | `dinov2_flash_attn_kernel` | `101` | `18,432 B` | `1` | `+0x160` (`56 B`) | `0 B` |
| `9` | `elementwise_add_kernel` | `12` | `0 B` | `0` | `+0x160` (`32 B`) | `0 B` |
| `10` | `two_stage_topk_gather_kernel` | `21` | `13,824 B` | `1` | `+0x160` (`56 B`) | `0 B` |
| `11` | `two_stage_refpoint_sine_kernel` | `32` | `0 B` | `0` | `+0x160` (`48 B`) | `0 B` |
| `12` | `ms_deform_attn_sampling_kernel` | `30` | `0 B` | `0` | `+0x160` (`72 B`) | `0 B` |
| `13` | `ms_deform_ca_fused_kernel` | `32` | `0 B` | `0` | `+0x160` (`64 B`) | `0 B` |
| `14` | `topk_decode_postproc_kernel` | `32` | `9,216 B` | `1` | `+0x160` (`56 B`) | `0 B` |
| `15` | `bilinear_upsample_nhwc_kernel` | `27` | `0 B` | `0` | `+0x160` (`48 B`) | `0 B` |
| `16` | `depthwise_conv3x3_nhwc_kernel` | `37` | `0 B` | `0` | `+0x160` (`48 B`) | `0 B` |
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

# 3. Sync source, build inside container, audit 0-dependency static ELF, and verify all 6 RF-DETR & Seg models
UNCUDA_RAID_DIR=/raid/uncuda \
UNCUDA_CONTAINER_NAME=uncuda-dgx-v100 \
UNCUDA_GPU_INDEX=0 \
  ./scripts/deploy_and_verify_dgx.sh user@dgx-host
```
