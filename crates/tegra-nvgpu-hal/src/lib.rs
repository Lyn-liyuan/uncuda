//! `tegra-nvgpu-hal` — Pure Rust Zero-`libc`, Zero-CUDA Tegra GPU Compute & SMMU HAL.
//!
//! Replaces `libcuda.so` and the NVIDIA userspace driver stack with direct Linux
//! `svc #0` syscalls against `/dev/nvmap` and `/dev/nvhost-*-gpu` (`/dev/nvgpu/igpu0/*`),
//! static SMMU 40-bit virtual address mapping, bare SASS program loading, bit-accurate
//! QMD descriptors, and single-kickoff static Pushbuffers.

pub mod nvgpu;
pub mod nvmap;
pub mod pushbuffer;
pub mod qmd;
pub mod syscall;

pub use nvgpu::{
    DeviceNodeTopology, GpuCharacteristics, MappedGpuBuffer, SubmitMode, TegraGpuContext,
    VaRegionAllocator, probe_gpu_characteristics,
};
pub use nvmap::{CpuCachePolicy, NvMapBuffer, NvMapClient};
pub use pushbuffer::{GpFifoEntry, PushbufferBuilder};
pub use qmd::{BlockDim, GridDim, QmdLaunchDesc, QmdReleaseSemaphore, build_cbank0_sm53, encode_qmd_v01_07};
pub use syscall::SysError;
