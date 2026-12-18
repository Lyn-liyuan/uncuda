//! `tegra-nvgpu-hal` — Pure Rust Zero-`libc`, Zero-CUDA Tegra GPU Compute & SMMU HAL.
//!
//! Replaces `libcuda.so` and the NVIDIA userspace driver stack with direct Linux
//! `svc #0` syscalls against `/dev/nvmap` and `/dev/nvhost-*-gpu` (`/dev/nvgpu/igpu0/*`),
//! static SMMU 40-bit virtual address mapping, bare SASS program loading, bit-accurate
//! QMD descriptors, and single-kickoff static Pushbuffers.

pub mod dgpu_rm_uvm;
pub mod nvgpu;
pub mod nvmap;
pub mod pushbuffer;
pub mod qmd;
pub mod syscall;

pub use dgpu_rm_uvm::{
    VOLTA_LOCAL_MEM_WINDOW_BASE, VOLTA_SHARED_MEM_WINDOW_BASE, VOLTA_UVA_ARENA_BASE,
    VOLTA_UVA_ARENA_SIZE,
};
pub use nvgpu::{
    DeviceNodeTopology, GpuCharacteristics, MappedGpuBuffer, SubmitMode, TegraGpuContext,
    VaRegionAllocator, probe_gpu_characteristics,
};
pub use nvmap::{CpuCachePolicy, NvMapBuffer, NvMapClient};
pub use pushbuffer::{GpFifoEntry, PushbufferBuilder};
pub use qmd::{
    BlockDim, CLASS_AMPERE_COMPUTE_B, CLASS_MAXWELL_COMPUTE_B, CLASS_PASCAL_COMPUTE_A,
    CLASS_VOLTA_COMPUTE_A, GridDim, QmdLaunchDesc, QmdReleaseSemaphore, build_cbank0_sm53,
    build_cbank0_sm70, encode_qmd_v01_07, encode_qmd_v02_02,
};
pub use syscall::SysError;
