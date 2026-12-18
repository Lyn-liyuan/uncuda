//! Tegra `/dev/nvhost-*-gpu` (L4T R32/R35) & `/dev/nvgpu/igpu0/*` (L4T R36) Direct Compute Driver.
//!
//! Manages:
//! - Hardware discovery (`NVGPU_GPU_IOCTL_GET_CHARACTERISTICS`),
//! - 40-bit SMMU Virtual Address Space (`NVGPU_GPU_IOCTL_ALLOC_AS`, `ALLOC_SPACE`, `MAP_BUFFER_EX`),
//! - Time-Slice Group (`TSG`) & Compute Channel (`0xB1C0` / `0xC3C0` / `0xC7C0`),
//! - GPFIFO submission (`SUBMIT_GPFIFO` on SM53/SM62 and `USERD` doorbell abstraction for SM72/SM87),
//! - Zero-copy mapping of external NV12 `DMA-BUF` video frames into the unified SMMU address space.

use crate::dgpu_rm_uvm::{
    DgpuRmUvmDriver, VOLTA_LOCAL_MEM_WINDOW_BASE, VOLTA_SHARED_MEM_WINDOW_BASE,
    VOLTA_UVA_ARENA_BASE, VOLTA_UVA_ARENA_SIZE, probe_dgpu_characteristics,
};
use crate::nvmap::{CpuCachePolicy, NvMapBuffer, NvMapClient};
use crate::pushbuffer::{GpFifoEntry, PushbufferBuilder};
use crate::syscall::{
    O_CLOEXEC, O_RDWR, SysError, iow, iowr, memory_barrier_sy, monotonic_ns, sys_close, sys_ioctl,
    sys_open, sys_poll_in,
};
use rfdetr_abi::smmu_map::{
    CTRL_REGION_BASE_VA, CTRL_REGION_SIZE, DATA_REGION_BASE_VA, DATA_REGION_SIZE,
    PROGRAM_REGION_BASE_VA, PROGRAM_REGION_SIZE, SMALL_DATA_REGION_BASE_VA,
    SMALL_DATA_REGION_SIZE,
};
use rfdetr_sass_pack::{KERNEL_COUNT, KernelId, PackedKernelOffset, pack_program_and_const2_regions};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

const NVGPU_GPU_IOCTL_MAGIC: u8 = b'G';
const NVGPU_TSG_IOCTL_MAGIC: u8 = b'T';
const NVGPU_CHAN_IOCTL_MAGIC: u8 = b'H';
const NVGPU_AS_IOCTL_MAGIC: u8 = b'A';

pub const NVGPU_GPU_FLAGS_SUPPORT_SYNC_FENCE_FDS: u64 = 1 << 3;
pub const NVGPU_GPU_FLAGS_SUPPORT_TSG: u64 = 1 << 8;
pub const NVGPU_GPU_FLAGS_SUPPORT_IO_COHERENCE: u64 = 1 << 20;
pub const NVGPU_GPU_FLAGS_SUPPORT_USERMODE_SUBMIT: u64 = 1 << 30;

const NVGPU_AS_ALLOC_SPACE_FLAGS_FIXED_OFFSET: u32 = 0x1;
const NVGPU_AS_MAP_BUFFER_FLAGS_FIXED_OFFSET: u32 = 1 << 0;
const NVGPU_AS_MAP_BUFFER_FLAGS_CACHEABLE: u32 = 1 << 2;
const NVGPU_AS_MAP_BUFFER_FLAGS_DIRECT_KIND_CTRL: u32 = 1 << 8;

const NVGPU_SUBMIT_GPFIFO_FLAGS_FENCE_GET: u32 = 1 << 1;
const NVGPU_SUBMIT_GPFIFO_FLAGS_HW_FORMAT: u32 = 1 << 2;
const NVGPU_SUBMIT_GPFIFO_FLAGS_SYNC_FENCE: u32 = 1 << 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuCharacteristics {
    pub arch: u32,
    pub impl_id: u32,
    pub rev: u32,
    pub num_gpc: u32,
    pub l2_cache_size: u64,
    pub on_board_video_memory_size: u64,
    pub num_tpc_per_gpc: u32,
    pub bus_type: u32,
    pub big_page_size: u32,
    pub compression_page_size: u32,
    pub pde_coverage_bit_count: u32,
    pub available_big_page_sizes: u32,
    pub flags: u64,
    pub twod_class: u32,
    pub threed_class: u32,
    pub compute_class: u32,
    pub gpfifo_class: u32,
    pub inline_to_memory_class: u32,
    pub dma_copy_class: u32,
    pub gpc_mask: u32,
    pub sm_arch_sm_version: u32,
    pub sm_arch_spa_version: u32,
    pub sm_arch_warp_count: u32,
    pub gpu_ioctl_nr_last: i16,
    pub tsg_ioctl_nr_last: i16,
    pub dbg_gpu_ioctl_nr_last: i16,
    pub ioctl_channel_nr_last: i16,
    pub as_ioctl_nr_last: i16,
    pub gpu_va_bit_count: u8,
    pub reserved: u8,
    pub max_fbps_count: u32,
    pub fbp_en_mask: u32,
    pub max_ltc_per_fbp: u32,
    pub max_lts_per_ltc: u32,
    pub max_tex_per_tpc: u32,
    pub max_gpc_count: u32,
    pub rop_l2_en_mask_deprecated: [u32; 2],
    pub chipname: [u8; 8],
    pub gr_compbit_store_base_hw: u64,
    pub gr_gobs_per_comptagline_per_slice: u32,
    pub num_ltc: u32,
    pub lts_per_ltc: u32,
    pub cbc_cache_line_size: u32,
    pub cbc_comptags_per_line: u32,
    pub map_buffer_batch_limit: u32,
    pub max_freq: u64,
    pub _tail_pad: [u64; 10],
}

impl GpuCharacteristics {
    pub fn chipname_str(&self) -> &str {
        let end = self
            .chipname
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.chipname.len());
        core::str::from_utf8(&self.chipname[..end]).unwrap_or("unknown")
    }

    pub const fn sm_major(&self) -> u32 {
        (self.sm_arch_sm_version >> 8) & 0xff
    }

    pub const fn sm_minor(&self) -> u32 {
        self.sm_arch_sm_version & 0xff
    }

    pub const fn supports_usermode_doorbell(&self) -> bool {
        (self.flags & NVGPU_GPU_FLAGS_SUPPORT_USERMODE_SUBMIT) != 0
    }

    pub const fn supports_io_coherence(&self) -> bool {
        (self.flags & NVGPU_GPU_FLAGS_SUPPORT_IO_COHERENCE) != 0
    }
}

#[repr(C)]
struct GetCharacteristicsArgs {
    buf_size: u64,
    buf_addr: u64,
}

#[repr(C)]
struct AllocAsArgs {
    big_page_size: u32,
    as_fd: i32,
    flags: u32,
    reserved: u32,
}

#[repr(C)]
struct OpenTsgArgs {
    tsg_fd: i32,
    reserved: u32,
}

#[repr(C)]
struct OpenChannelArgs {
    channel_or_runlist: i32,
}

#[repr(C)]
struct AsBindChannelArgs {
    channel_fd: u32,
}

#[repr(C)]
struct AsAllocSpaceArgs {
    pages: u32,
    page_size: u32,
    flags: u32,
    padding: u32,
    offset: u64,
}

#[repr(C)]
struct AsMapBufferExArgs {
    flags: u32,
    compr_kind: i16,
    incompr_kind: i16,
    dmabuf_fd: u32,
    page_size: u32,
    buffer_offset: u64,
    mapping_size: u64,
    offset: u64,
}

#[repr(C)]
struct AsUnmapBufferArgs {
    offset: u64,
}

#[repr(C)]
struct AllocGpfifoExArgs {
    num_entries: u32,
    num_inflight_jobs: u32,
    flags: u32,
    reserved: [u32; 5],
}

#[repr(C)]
struct AllocObjCtxArgs {
    class_num: u32,
    flags: u32,
    obj_id: u64,
}

#[repr(C)]
struct SetErrorNotifierArgs {
    offset: u64,
    size: u64,
    mem: u32,
    padding: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvgpuFence {
    id: u32,
    value: u32,
}

#[repr(C)]
struct SubmitGpfifoArgs {
    gpfifo: u64,
    num_entries: u32,
    flags: u32,
    fence: NvgpuFence,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NvgpuErrorNotification {
    pub ns_lo: u32,
    pub ns_hi: u32,
    pub info32: u32,
    pub info16: u16,
    pub status: u16,
}

#[repr(C)]
struct L2FbArgs {
    /// bit 0: l2_flush, bit 1: l2_invalidate, bit 2: fb_flush
    flags: u32,
    reserved: u32,
}

const NVGPU_GPU_IOCTL_GET_CHARACTERISTICS: u64 =
    iowr::<GetCharacteristicsArgs>(NVGPU_GPU_IOCTL_MAGIC, 5);
const NVGPU_GPU_IOCTL_ALLOC_AS: u64 = iowr::<AllocAsArgs>(NVGPU_GPU_IOCTL_MAGIC, 8);
const NVGPU_GPU_IOCTL_OPEN_TSG: u64 = iowr::<OpenTsgArgs>(NVGPU_GPU_IOCTL_MAGIC, 9);
const NVGPU_GPU_IOCTL_OPEN_CHANNEL: u64 = iowr::<OpenChannelArgs>(NVGPU_GPU_IOCTL_MAGIC, 11);
const NVGPU_GPU_IOCTL_FLUSH_L2: u64 = iowr::<L2FbArgs>(NVGPU_GPU_IOCTL_MAGIC, 12);

const NVGPU_TSG_IOCTL_BIND_CHANNEL: u64 = iow::<i32>(NVGPU_TSG_IOCTL_MAGIC, 1);

const NVGPU_AS_IOCTL_BIND_CHANNEL: u64 = iowr::<AsBindChannelArgs>(NVGPU_AS_IOCTL_MAGIC, 1);
const NVGPU_AS_IOCTL_UNMAP_BUFFER: u64 = iowr::<AsUnmapBufferArgs>(NVGPU_AS_IOCTL_MAGIC, 5);
const NVGPU_AS_IOCTL_ALLOC_SPACE: u64 = iowr::<AsAllocSpaceArgs>(NVGPU_AS_IOCTL_MAGIC, 6);
const NVGPU_AS_IOCTL_MAP_BUFFER_EX: u64 = iowr::<AsMapBufferExArgs>(NVGPU_AS_IOCTL_MAGIC, 7);

const NVGPU_IOCTL_CHANNEL_SET_TIMEOUT: u64 =
    iow::<u32>(NVGPU_CHAN_IOCTL_MAGIC, 11);
const NVGPU_IOCTL_CHANNEL_SUBMIT_GPFIFO: u64 =
    iowr::<SubmitGpfifoArgs>(NVGPU_CHAN_IOCTL_MAGIC, 107);
const NVGPU_IOCTL_CHANNEL_ALLOC_OBJ_CTX: u64 =
    iowr::<AllocObjCtxArgs>(NVGPU_CHAN_IOCTL_MAGIC, 108);
const NVGPU_IOCTL_CHANNEL_SET_ERROR_NOTIFIER: u64 =
    iowr::<SetErrorNotifierArgs>(NVGPU_CHAN_IOCTL_MAGIC, 111);
const NVGPU_IOCTL_CHANNEL_ALLOC_GPFIFO_EX: u64 =
    iow::<AllocGpfifoExArgs>(NVGPU_CHAN_IOCTL_MAGIC, 123);

/// Device topology detected at runtime (L4T R32/R35, L4T R36 Orin, or Discrete NVIDIA dGPU RM+UVM).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceNodeTopology {
    /// `/dev/nvhost-ctrl-gpu`, `/dev/nvhost-as-gpu`, `/dev/nvhost-tsg-gpu`, `/dev/nvhost-gpu`
    L4tNvhostGpu,
    /// `/dev/nvgpu/igpu0/ctrl`, ...
    L4tR36Igpu0,
    /// `/dev/nvidiactl` + `/dev/nvidia<N>` + `/dev/nvidia-uvm` (Discrete PCIe/NVLink dGPU, e.g., Tesla V100)
    NvidiaDgpuRmUvm,
}

impl DeviceNodeTopology {
    pub const fn ctrl_path_str(self) -> &'static str {
        match self {
            Self::L4tNvhostGpu => "/dev/nvhost-ctrl-gpu",
            Self::L4tR36Igpu0 => "/dev/nvgpu/igpu0/ctrl",
            Self::NvidiaDgpuRmUvm => "/dev/nvidiactl",
        }
    }
}

/// Hardware submission transport selected from `GpuCharacteristics.flags`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitMode {
    /// Single `NVGPU_IOCTL_CHANNEL_SUBMIT_GPFIFO` kickoff per static Pushbuffer (SM53/SM62).
    KernelGpfifoSingleKickoff,
    /// Volta/Ampere (`SM72`/`SM87`) usermode `USERD` `GP_PUT` + MMIO `work_submit_token` doorbell.
    UsermodeDoorbell,
}

/// Coalescing first-fit GPU SMMU Virtual Address region allocator.
///
/// Reclaims freed GPU VA intervals immediately when `MappedGpuBuffer` drops or
/// `TegraGpuContext::unmap_gpu_va` unmaps an external `DMA-BUF`, preventing
/// monotonic VA exhaustion across long-running inference / streaming sessions.
#[derive(Debug)]
pub struct VaRegionAllocator {
    base_va: u64,
    end_va: u64,
    granularity: u64,
    /// Sorted, non-overlapping, coalesced free intervals `(start_va, byte_len)`.
    free_ranges: Vec<(u64, u64)>,
}

impl VaRegionAllocator {
    pub fn new(base_va: u64, size_bytes: u64, granularity: u64) -> Self {
        assert!(granularity.is_power_of_two(), "VA granularity must be a power of two");
        assert!(size_bytes >= granularity && (size_bytes & (granularity - 1)) == 0);
        Self {
            base_va,
            end_va: base_va + size_bytes,
            granularity,
            free_ranges: vec![(base_va, size_bytes)],
        }
    }

    pub fn alloc(&mut self, requested_bytes: u64) -> Result<(u64, u64), SysError> {
        let mask = self.granularity - 1;
        let aligned_len = (requested_bytes.max(self.granularity) + mask) & !mask;
        for idx in 0..self.free_ranges.len() {
            let (start, len) = self.free_ranges[idx];
            if len >= aligned_len {
                if len == aligned_len {
                    self.free_ranges.remove(idx);
                } else {
                    self.free_ranges[idx] = (start + aligned_len, len - aligned_len);
                }
                return Ok((start, aligned_len));
            }
        }
        Err(SysError::new(
            28,
            "SMMU GPU virtual address region exhausted (ENOSPC)",
        ))
    }

    pub fn free(&mut self, va: u64, aligned_len: u64) {
        if aligned_len == 0 {
            return;
        }
        debug_assert!(
            va >= self.base_va && va + aligned_len <= self.end_va,
            "freed GPU VA range [0x{va:x}..0x{:x}) outside region [0x{:x}..0x{:x})",
            va + aligned_len,
            self.base_va,
            self.end_va
        );
        debug_assert_eq!(va & (self.granularity - 1), 0);
        debug_assert_eq!(aligned_len & (self.granularity - 1), 0);

        let idx = self.free_ranges.partition_point(|&(s, _)| s < va);
        self.free_ranges.insert(idx, (va, aligned_len));

        // Coalesce with successor if contiguous
        if idx + 1 < self.free_ranges.len() {
            let (cur_s, cur_l) = self.free_ranges[idx];
            let (next_s, next_l) = self.free_ranges[idx + 1];
            if cur_s + cur_l == next_s {
                self.free_ranges[idx] = (cur_s, cur_l + next_l);
                self.free_ranges.remove(idx + 1);
            }
        }

        // Coalesce with predecessor if contiguous
        if idx > 0 {
            let (prev_s, prev_l) = self.free_ranges[idx - 1];
            let (cur_s, cur_l) = self.free_ranges[idx];
            if prev_s + prev_l == cur_s {
                self.free_ranges[idx - 1] = (prev_s, prev_l + cur_l);
                self.free_ranges.remove(idx);
            }
        }
    }

    pub fn total_free_bytes(&self) -> u64 {
        self.free_ranges.iter().map(|&(_, len)| len).sum()
    }
}

struct OwnedFd(i32);

impl OwnedFd {
    #[inline]
    const fn raw(&self) -> i32 {
        self.0
    }
}

impl Drop for OwnedFd {
    fn drop(&mut self) {
        if self.0 >= 0 {
            let _ = sys_close(self.0);
            self.0 = -1;
        }
    }
}

/// A buffer allocated via `nvmap` and mapped at a fixed 40-bit GPU SMMU Virtual Address.
pub struct MappedGpuBuffer {
    pub buf: NvMapBuffer,
    pub gpu_va: u64,
    reserved_va_len: u64,
    as_fd: i32,
    va_pool: Option<Arc<Mutex<VaRegionAllocator>>>,
}

impl MappedGpuBuffer {
    pub fn unmap_on_drop(&mut self) {
        if self.gpu_va != 0 {
            let va = self.gpu_va;
            let len = self.reserved_va_len;
            self.gpu_va = 0;
            self.reserved_va_len = 0;
            if self.as_fd >= 0 {
                let mut arg = AsUnmapBufferArgs { offset: va };
                let _ = unsafe {
                    sys_ioctl(
                        self.as_fd,
                        NVGPU_AS_IOCTL_UNMAP_BUFFER,
                        (&mut arg as *mut AsUnmapBufferArgs) as usize,
                        "NVGPU_AS_IOCTL_UNMAP_BUFFER",
                    )
                };
            } else {
                self.buf.teardown_dgpu_if_any();
            }
            if let Some(pool) = self.va_pool.take()
                && let Ok(mut guard) = pool.lock()
            {
                guard.free(va, len);
            }
        }
    }
}

impl Drop for MappedGpuBuffer {
    fn drop(&mut self) {
        self.unmap_on_drop();
    }
}

/// Probe Tegra `/dev/nvhost-ctrl-gpu` (`/dev/nvgpu/igpu0/ctrl`) or discrete dGPU `/dev/nvidiactl`
/// without allocating compute channels.
pub fn probe_gpu_characteristics() -> Result<(DeviceNodeTopology, GpuCharacteristics), SysError> {
    let (topo, ctrl_fd) = match sys_open(b"/dev/nvhost-ctrl-gpu\0", O_RDWR | O_CLOEXEC) {
        Ok(fd) => (DeviceNodeTopology::L4tNvhostGpu, fd),
        Err(_) => match sys_open(b"/dev/nvgpu/igpu0/ctrl\0", O_RDWR | O_CLOEXEC) {
            Ok(fd) => (DeviceNodeTopology::L4tR36Igpu0, fd),
            Err(_) => {
                let ch = probe_dgpu_characteristics()?;
                return Ok((DeviceNodeTopology::NvidiaDgpuRmUvm, ch));
            }
        },
    };

    let mut ch = GpuCharacteristics::default();
    let mut req = GetCharacteristicsArgs {
        buf_size: core::mem::size_of::<GpuCharacteristics>() as u64,
        buf_addr: (&mut ch as *mut GpuCharacteristics) as u64,
    };
    let res = unsafe {
        sys_ioctl(
            ctrl_fd,
            NVGPU_GPU_IOCTL_GET_CHARACTERISTICS,
            (&mut req as *mut GetCharacteristicsArgs) as usize,
            "NVGPU_GPU_IOCTL_GET_CHARACTERISTICS",
        )
    };
    let _ = sys_close(ctrl_fd);
    res?;
    Ok((topo, ch))
}

/// Live Zero-CUDA Tegra GPU Compute Context (`nvmap` + SMMU `AS` + `TSG` + `0xB1C0` Channel
/// + preloaded Bare SASS Program Region & Constant2 Literal Pool).
///
/// Field declaration order guarantees deterministic teardown: all SMMU-mapped buffers unmap
/// against live `as_fd` and release handles against live `nvmap` BEFORE device fds close.
pub struct TegraGpuContext {
    pub topology: DeviceNodeTopology,
    pub props: GpuCharacteristics,
    pub submit_mode: SubmitMode,
    /// Detected GPU big-page size (`65536` on GM20B).
    big_page_size: u32,
    /// Per-kernel `program_offset` and `c[0x2]` offsets for all 15 embedded bare-SASS kernels.
    kernel_offsets: [PackedKernelOffset; KERNEL_COUNT],
    /// Monotonically increasing channel report sequence counter.
    next_report_seq: u32,
    /// Reclaimable VA allocator for `CTRL_REGION` (`0x01_0000_0000..`, 64 MiB, 4KB pages, 64KB stride).
    ctrl_va_pool: Arc<Mutex<VaRegionAllocator>>,
    /// Reclaimable VA allocator for `SMALL_DATA_REGION` (`0x02_0000_0000..`, 512 MiB, 4KB pages, 64KB stride).
    small_data_va_pool: Arc<Mutex<VaRegionAllocator>>,
    /// Active external DMA-BUF VA reservations (`gpu_va -> reserved_va_len`) for reclamation on `unmap_gpu_va`.
    external_va_map: Mutex<BTreeMap<u64, u64>>,
    /// Reclaimable VA allocator for `DATA_REGION` (`0x0f_0000_0000..`, 1536 MiB, 64KB big pages).
    data_va_pool: Arc<Mutex<VaRegionAllocator>>,
    /// Host channel report semaphore & scratch control page (`0x01_0000_0000`).
    ctrl_sem_buf: MappedGpuBuffer,
    /// Dummy local-memory & texture header/sampler pool buffer (`0x0f_f000_0000`).
    _dummy_tex_buf: MappedGpuBuffer,
    /// Stripped Bare-SASS Program Region mapped at `0x0e_0000_0000` (`64 KiB` big page).
    _program_buf: MappedGpuBuffer,
    /// Optional Constant Bank 2 (`c[0x2]`) compiler literal pool buffer in `0x0f_0000_0000`.
    const2_buf: MappedGpuBuffer,
    /// Channel error notification unified page (`NvgpuErrorNotification`).
    err_notifier_buf: NvMapBuffer,
    ch_fd: OwnedFd,
    _tsg_fd: OwnedFd,
    as_fd: OwnedFd,
    ctrl_fd: OwnedFd,
    pub nvmap: NvMapClient,
    dgpu_driver: Option<DgpuRmUvmDriver>,
}

impl TegraGpuContext {
    /// Initialize a complete zero-CUDA GPU compute context, upload all embedded bare-SASS
    /// machine-code kernels, and run 1-time Compute Engine (`0xB1C0` Tegra or `0xC3C0` Volta dGPU) bring-up.
    pub fn init() -> Result<Self, SysError> {
        let (topology, raw_ctrl_fd) = match sys_open(b"/dev/nvhost-ctrl-gpu\0", O_RDWR | O_CLOEXEC) {
            Ok(fd) => (DeviceNodeTopology::L4tNvhostGpu, fd),
            Err(_) => match sys_open(b"/dev/nvgpu/igpu0/ctrl\0", O_RDWR | O_CLOEXEC) {
                Ok(fd) => (DeviceNodeTopology::L4tR36Igpu0, fd),
                Err(_) => return Self::init_dgpu(),
            },
        };
        let ctrl_fd = OwnedFd(raw_ctrl_fd);

        let mut props = GpuCharacteristics::default();
        let mut char_req = GetCharacteristicsArgs {
            buf_size: core::mem::size_of::<GpuCharacteristics>() as u64,
            buf_addr: (&mut props as *mut GpuCharacteristics) as u64,
        };
        unsafe {
            sys_ioctl(
                ctrl_fd.raw(),
                NVGPU_GPU_IOCTL_GET_CHARACTERISTICS,
                (&mut char_req as *mut GetCharacteristicsArgs) as usize,
                "NVGPU_GPU_IOCTL_GET_CHARACTERISTICS",
            )?;
        }

        let nvmap = NvMapClient::open()?;
        let big_pg = if props.big_page_size > 0 {
            props.big_page_size
        } else {
            65536
        };

        // 1. Allocate 40-bit SMMU GPU Virtual Address Space
        let mut as_args = AllocAsArgs {
            big_page_size: big_pg,
            as_fd: 0,
            flags: 0,
            reserved: 0,
        };
        unsafe {
            sys_ioctl(
                ctrl_fd.raw(),
                NVGPU_GPU_IOCTL_ALLOC_AS,
                (&mut as_args as *mut AllocAsArgs) as usize,
                "NVGPU_GPU_IOCTL_ALLOC_AS",
            )?;
        }
        let as_fd = OwnedFd(as_args.as_fd);

        // Reserve deterministic fixed-offset VA partitions matching GM20B SMMU PDE zones:
        // - Region 0 (< 0x0e_0000_0000) = 4 KiB small-page zone:
        //   * Control / Pushbuffer / Semaphores: 0x01_0000_0000 (64 MiB, 4KB pages)
        //   * External 4KB-granular DMA-BUF window: 0x02_0000_0000 (512 MiB, 4KB pages)
        Self::reserve_va_space(as_fd.raw(), CTRL_REGION_BASE_VA, CTRL_REGION_SIZE, 4096)?;
        Self::reserve_va_space(
            as_fd.raw(),
            SMALL_DATA_REGION_BASE_VA,
            SMALL_DATA_REGION_SIZE,
            4096,
        )?;
        // - Region 1 (>= 0x0e_0000_0000) = 64 KiB big-page zone (16x higher GMMU TLB coverage):
        //   * Bare SASS Program Region: 0x0e_0000_0000 (16 MiB, 64KB big pages)
        //   * Unified Data / QMD / Constant Banks / Weights / Arena: 0x0f_0000_0000 (1536 MiB, 64KB big pages)
        //   * Dummy Texture / Local Memory window region: 0x0f_f000_0000 (4 MiB, 64KB big pages)
        Self::reserve_va_space(as_fd.raw(), PROGRAM_REGION_BASE_VA, PROGRAM_REGION_SIZE, big_pg)?;
        Self::reserve_va_space(as_fd.raw(), DATA_REGION_BASE_VA, DATA_REGION_SIZE, big_pg)?;
        let dummy_region_va: u64 = 0x0f_f000_0000;
        Self::reserve_va_space(as_fd.raw(), dummy_region_va, 4 * 1024 * 1024, big_pg)?;

        // 2. Open TSG & Compute Channel, bind AS + TSG, allocate GPFIFO & Compute Object (`0xB1C0`)
        let mut tsg_args = OpenTsgArgs {
            tsg_fd: 0,
            reserved: 0,
        };
        unsafe {
            sys_ioctl(
                ctrl_fd.raw(),
                NVGPU_GPU_IOCTL_OPEN_TSG,
                (&mut tsg_args as *mut OpenTsgArgs) as usize,
                "NVGPU_GPU_IOCTL_OPEN_TSG",
            )?;
        }
        let tsg_fd = OwnedFd(tsg_args.tsg_fd);

        let mut ch_args = OpenChannelArgs {
            channel_or_runlist: -1,
        };
        unsafe {
            sys_ioctl(
                ctrl_fd.raw(),
                NVGPU_GPU_IOCTL_OPEN_CHANNEL,
                (&mut ch_args as *mut OpenChannelArgs) as usize,
                "NVGPU_GPU_IOCTL_OPEN_CHANNEL",
            )?;
        }
        let ch_fd = OwnedFd(ch_args.channel_or_runlist);

        let mut bind_as = AsBindChannelArgs {
            channel_fd: ch_fd.raw() as u32,
        };
        unsafe {
            sys_ioctl(
                as_fd.raw(),
                NVGPU_AS_IOCTL_BIND_CHANNEL,
                (&mut bind_as as *mut AsBindChannelArgs) as usize,
                "NVGPU_AS_IOCTL_BIND_CHANNEL",
            )?;
        }

        let mut bind_ch_fd = ch_fd.raw();
        unsafe {
            sys_ioctl(
                tsg_fd.raw(),
                NVGPU_TSG_IOCTL_BIND_CHANNEL,
                (&mut bind_ch_fd as *mut i32) as usize,
                "NVGPU_TSG_IOCTL_BIND_CHANNEL",
            )?;
        }

        let mut gpfifo_args = AllocGpfifoExArgs {
            num_entries: 1024,
            num_inflight_jobs: 0,
            flags: 0,
            reserved: [0; 5],
        };
        unsafe {
            sys_ioctl(
                ch_fd.raw(),
                NVGPU_IOCTL_CHANNEL_ALLOC_GPFIFO_EX,
                (&mut gpfifo_args as *mut AllocGpfifoExArgs) as usize,
                "NVGPU_IOCTL_CHANNEL_ALLOC_GPFIFO_EX",
            )?;
        }

        let mut obj_args = AllocObjCtxArgs {
            class_num: props.compute_class,
            flags: 0,
            obj_id: 0,
        };
        unsafe {
            sys_ioctl(
                ch_fd.raw(),
                NVGPU_IOCTL_CHANNEL_ALLOC_OBJ_CTX,
                (&mut obj_args as *mut AllocObjCtxArgs) as usize,
                "NVGPU_IOCTL_CHANNEL_ALLOC_OBJ_CTX",
            )?;
        }

        let mut wdt_timeout_ms: u32 = 15_000;
        let _ = unsafe {
            sys_ioctl(
                ch_fd.raw(),
                NVGPU_IOCTL_CHANNEL_SET_TIMEOUT,
                (&mut wdt_timeout_ms as *mut u32) as usize,
                "NVGPU_IOCTL_CHANNEL_SET_TIMEOUT",
            )
        };

        let err_notifier_buf = nvmap.alloc_buffer(4096, 4096, CpuCachePolicy::WriteCombine)?;
        let mut err_args = SetErrorNotifierArgs {
            offset: 0,
            size: 4096,
            mem: err_notifier_buf.dmabuf_fd() as u32,
            padding: 0,
        };
        unsafe {
            sys_ioctl(
                ch_fd.raw(),
                NVGPU_IOCTL_CHANNEL_SET_ERROR_NOTIFIER,
                (&mut err_args as *mut SetErrorNotifierArgs) as usize,
                "NVGPU_IOCTL_CHANNEL_SET_ERROR_NOTIFIER",
            )?;
        }

        // Initialize reclaimable SMMU VA pools
        let ctrl_va_pool = Arc::new(Mutex::new(VaRegionAllocator::new(
            CTRL_REGION_BASE_VA,
            CTRL_REGION_SIZE,
            0x10000,
        )));
        let small_data_va_pool = Arc::new(Mutex::new(VaRegionAllocator::new(
            SMALL_DATA_REGION_BASE_VA,
            SMALL_DATA_REGION_SIZE,
            0x10000,
        )));
        let data_va_pool = Arc::new(Mutex::new(VaRegionAllocator::new(
            DATA_REGION_BASE_VA,
            DATA_REGION_SIZE,
            big_pg as u64,
        )));

        // 3. Map Bare SASS Program Region (`0x0e_0000_0000`) & Constant2 Pool (`0x0f_0000_0000`)
        let (prog_bytes, const2_bytes, kernel_offsets) = pack_program_and_const2_regions();
        let mut prog_nvbuf = nvmap.alloc_buffer(
            prog_bytes.len().max(big_pg as usize),
            big_pg,
            CpuCachePolicy::WriteCombine,
        )?;
        prog_nvbuf.write_bytes(0, &prog_bytes);
        let prog_len = prog_nvbuf.size() as u64;
        let program_buf = Self::map_fixed(
            as_fd.raw(),
            prog_nvbuf,
            PROGRAM_REGION_BASE_VA,
            prog_len,
            big_pg,
            true,
            None,
        )?;

        let mut c2_nvbuf = nvmap.alloc_buffer(
            const2_bytes.len().max(big_pg as usize),
            big_pg,
            CpuCachePolicy::WriteCombine,
        )?;
        if !const2_bytes.is_empty() {
            c2_nvbuf.write_bytes(0, &const2_bytes);
        }
        let (c2_va, c2_step) = data_va_pool
            .lock()
            .unwrap()
            .alloc(c2_nvbuf.size() as u64)?;
        let const2_buf = match Self::map_fixed(
            as_fd.raw(),
            c2_nvbuf,
            c2_va,
            c2_step,
            big_pg,
            true,
            Some(Arc::clone(&data_va_pool)),
        ) {
            Ok(b) => b,
            Err(e) => {
                data_va_pool.lock().unwrap().free(c2_va, c2_step);
                return Err(e);
            }
        };

        let scratch_total_bytes = 512 * 1024usize; // 256 KiB per SM across 2 SMs
        let dummy_nvbuf =
            nvmap.alloc_buffer(scratch_total_bytes, big_pg, CpuCachePolicy::WriteCombine)?;
        let dummy_len = dummy_nvbuf.size() as u64;
        let dummy_tex_buf = Self::map_fixed(
            as_fd.raw(),
            dummy_nvbuf,
            dummy_region_va,
            dummy_len,
            big_pg,
            true,
            None,
        )?;

        let ctrl_sem_nvbuf = nvmap.alloc_buffer(4096, 4096, CpuCachePolicy::WriteCombine)?;
        let (sem_va, sem_step) = ctrl_va_pool
            .lock()
            .unwrap()
            .alloc(ctrl_sem_nvbuf.size() as u64)?;
        let ctrl_sem_buf = match Self::map_fixed(
            as_fd.raw(),
            ctrl_sem_nvbuf,
            sem_va,
            sem_step,
            4096,
            false,
            Some(Arc::clone(&ctrl_va_pool)),
        ) {
            Ok(b) => b,
            Err(e) => {
                ctrl_va_pool.lock().unwrap().free(sem_va, sem_step);
                return Err(e);
            }
        };

        let submit_mode = if props.supports_usermode_doorbell() {
            // Note: GM20B has bit 30 == 0; Xavier/Orin can upgrade to SETUP_BIND + USERD doorbell.
            SubmitMode::KernelGpfifoSingleKickoff
        } else {
            SubmitMode::KernelGpfifoSingleKickoff
        };

        let mut ctx = Self {
            topology,
            props,
            submit_mode,
            big_page_size: big_pg,
            kernel_offsets,
            next_report_seq: 1,
            ctrl_va_pool,
            small_data_va_pool,
            external_va_map: Mutex::new(BTreeMap::new()),
            data_va_pool,
            ctrl_sem_buf,
            _dummy_tex_buf: dummy_tex_buf,
            _program_buf: program_buf,
            const2_buf,
            err_notifier_buf,
            ch_fd,
            _tsg_fd: tsg_fd,
            as_fd,
            ctrl_fd,
            nvmap,
            dgpu_driver: None,
        };

        // 4. Execute 1-time Compute Engine (`0xB1C0`) initialization pushbuffer & verify hardware semaphore
        let mut init_pb = PushbufferBuilder::with_capacity(256);
        let init_seq = ctx.next_report_seq();
        init_pb.emit_compute_channel_init_sm53(
            ctx.props.sm_arch_spa_version,
            PROGRAM_REGION_BASE_VA,
            dummy_region_va,
            256 * 1024,
            dummy_region_va,
            ctx.ctrl_sem_buf.gpu_va,
            init_seq,
        );
        let mut init_pb_buf = ctx.alloc_ctrl_buffer(4096)?;
        init_pb_buf.buf.write_bytes(0, init_pb.as_bytes());
        ctx.submit_pushbuffer(&init_pb_buf, init_pb.word_len(), 5000)?;

        let hw_seq = ctx.ctrl_sem_buf.buf.read_volatile_u32(0);
        if hw_seq != init_seq {
            return Err(SysError::new(
                5,
                "GPU compute channel init semaphore mismatch after GPFIFO sync",
            ));
        }

        Ok(ctx)
    }

    fn alloc_dgpu_mapped(
        drv: &DgpuRmUvmDriver,
        pool: &Arc<Mutex<VaRegionAllocator>>,
        size: usize,
        prefer_vidmem: bool,
    ) -> Result<MappedGpuBuffer, SysError> {
        let align = 0x20_0000usize; // 2 MiB UVM/BAR1 page granularity
        let aligned_size = (size.max(align) + align - 1) & !(align - 1);
        let (va, step) = pool.lock().unwrap().alloc(aligned_size as u64)?;
        match drv.alloc_unified_at(va, aligned_size, prefer_vidmem, false) {
            Ok(alloc) => Ok(MappedGpuBuffer {
                buf: NvMapBuffer::from_dgpu_allocation(alloc),
                gpu_va: va,
                reserved_va_len: step,
                as_fd: -1,
                va_pool: Some(Arc::clone(pool)),
            }),
            Err(e) => {
                pool.lock().unwrap().free(va, step);
                Err(e)
            }
        }
    }

    /// Initialize a Zero-`libcuda.so` Discrete NVIDIA dGPU (`RM` + `UVM` + Volta `0xC36F`/`0xC3C0`
    /// + `VOLTA_USERMODE_A` MMIO Doorbell) compute context (e.g., Tesla V100-DGXS-16GB `sm_70`).
    fn init_dgpu() -> Result<Self, SysError> {
        let uva_pool = Arc::new(Mutex::new(VaRegionAllocator::new(
            VOLTA_UVA_ARENA_BASE,
            VOLTA_UVA_ARENA_SIZE,
            0x20_0000,
        )));
        let drv = DgpuRmUvmDriver::open_and_init_channel(&mut |bytes| {
            Ok(uva_pool.lock().unwrap().alloc(bytes)?.0)
        })?;
        let props = drv.props;
        let big_pg = if props.big_page_size > 0 {
            props.big_page_size
        } else {
            65536
        };
        let nvmap = NvMapClient::open()?;

        let (prog_bytes, const2_bytes, kernel_offsets) = pack_program_and_const2_regions();
        let mut program_buf = Self::alloc_dgpu_mapped(&drv, &uva_pool, prog_bytes.len(), true)?;
        program_buf.buf.write_bytes(0, &prog_bytes);

        let mut const2_buf = Self::alloc_dgpu_mapped(&drv, &uva_pool, const2_bytes.len().max(4096), true)?;
        if !const2_bytes.is_empty() {
            const2_buf.buf.write_bytes(0, &const2_bytes);
        }

        // 10 MiB HBM2 scratch: [0..4 MiB) circular buffer, [4..6 MiB) dummy tex pool, [6..10 MiB) local-mem backing
        let dummy_tex_buf = Self::alloc_dgpu_mapped(&drv, &uva_pool, 10 * 1024 * 1024, true)?;
        // Coherent PCIe Sysmem report semaphore page for 0-syscall CPU doorbell completion polling
        let ctrl_sem_buf = Self::alloc_dgpu_mapped(&drv, &uva_pool, 4096, false)?;

        let mut ctx = Self {
            topology: DeviceNodeTopology::NvidiaDgpuRmUvm,
            props,
            submit_mode: SubmitMode::UsermodeDoorbell,
            big_page_size: big_pg,
            kernel_offsets,
            next_report_seq: 1,
            ctrl_va_pool: Arc::clone(&uva_pool),
            small_data_va_pool: Arc::clone(&uva_pool),
            external_va_map: Mutex::new(BTreeMap::new()),
            data_va_pool: Arc::clone(&uva_pool),
            ctrl_sem_buf,
            _dummy_tex_buf: dummy_tex_buf,
            _program_buf: program_buf,
            const2_buf,
            err_notifier_buf: NvMapBuffer::empty_placeholder(),
            ch_fd: OwnedFd(-1),
            _tsg_fd: OwnedFd(-1),
            as_fd: OwnedFd(-1),
            ctrl_fd: OwnedFd(-1),
            nvmap,
            dgpu_driver: Some(drv),
        };

        // Execute 1-time `VOLTA_COMPUTE_A (0xC3C0)` channel initialization via USERD MMIO Doorbell
        let mut init_pb = PushbufferBuilder::with_capacity(256);
        let init_seq = ctx.next_report_seq();
        let total_tpc = (ctx.props.num_gpc * ctx.props.num_tpc_per_gpc).max(1);
        init_pb.emit_compute_channel_init_volta(
            ctx.props.compute_class,
            ctx.props.sm_arch_spa_version,
            VOLTA_SHARED_MEM_WINDOW_BASE,
            VOLTA_LOCAL_MEM_WINDOW_BASE,
            ctx._dummy_tex_buf.gpu_va,
            0x1_0000,
            total_tpc,
            ctx._dummy_tex_buf.gpu_va + 0x0040_0000,
            ctx.ctrl_sem_buf.gpu_va,
            init_seq,
        );
        let mut init_pb_buf = ctx.alloc_ctrl_buffer(4096)?;
        init_pb_buf.buf.write_bytes(0, init_pb.as_bytes());
        ctx.submit_pushbuffer(&init_pb_buf, init_pb.word_len(), 5000)?;

        let hw_seq = ctx.ctrl_sem_buf.buf.read_volatile_u32(0);
        if hw_seq != init_seq {
            return Err(SysError::new(
                5,
                "Volta 0xC3C0 compute channel init semaphore mismatch after USERD doorbell",
            ));
        }

        Ok(ctx)
    }

    fn reserve_va_space(as_fd: i32, base_va: u64, size_bytes: u64, page_size: u32) -> Result<(), SysError> {
        let pages = (size_bytes / (page_size as u64)) as u32;
        let mut arg = AsAllocSpaceArgs {
            pages,
            page_size,
            flags: NVGPU_AS_ALLOC_SPACE_FLAGS_FIXED_OFFSET,
            padding: 0,
            offset: base_va,
        };
        unsafe {
            sys_ioctl(
                as_fd,
                NVGPU_AS_IOCTL_ALLOC_SPACE,
                (&mut arg as *mut AsAllocSpaceArgs) as usize,
                "NVGPU_AS_IOCTL_ALLOC_SPACE",
            )?;
        }
        Ok(())
    }

    fn map_fixed(
        as_fd: i32,
        buf: NvMapBuffer,
        target_va: u64,
        reserved_va_len: u64,
        page_size: u32,
        gpu_cacheable: bool,
        va_pool: Option<Arc<Mutex<VaRegionAllocator>>>,
    ) -> Result<MappedGpuBuffer, SysError> {
        let mut flags =
            NVGPU_AS_MAP_BUFFER_FLAGS_FIXED_OFFSET | NVGPU_AS_MAP_BUFFER_FLAGS_DIRECT_KIND_CTRL;
        if gpu_cacheable {
            flags |= NVGPU_AS_MAP_BUFFER_FLAGS_CACHEABLE;
        }
        let mut arg = AsMapBufferExArgs {
            flags,
            compr_kind: -1,
            incompr_kind: 0,
            dmabuf_fd: buf.dmabuf_fd() as u32,
            page_size,
            buffer_offset: 0,
            mapping_size: buf.size() as u64,
            offset: target_va,
        };
        unsafe {
            sys_ioctl(
                as_fd,
                NVGPU_AS_IOCTL_MAP_BUFFER_EX,
                (&mut arg as *mut AsMapBufferExArgs) as usize,
                "NVGPU_AS_IOCTL_MAP_BUFFER_EX",
            )?;
        }
        Ok(MappedGpuBuffer {
            buf,
            gpu_va: arg.offset,
            reserved_va_len,
            as_fd,
            va_pool,
        })
    }

    #[inline]
    pub fn next_report_seq(&mut self) -> u32 {
        let s = self.next_report_seq;
        self.next_report_seq = self.next_report_seq.wrapping_add(1).max(1);
        s
    }

    #[inline]
    pub fn report_semaphore_va(&self) -> u64 {
        self.ctrl_sem_buf.gpu_va
    }

    #[inline]
    pub fn read_report_semaphore(&self) -> u32 {
        self.ctrl_sem_buf.buf.read_volatile_u32(0)
    }

    /// Look up the `PROGRAM_REGION` byte offset, full GPU VA, and optional `c[0x2]` `(gpu_va, size)` for an embedded bare-SASS kernel.
    pub fn kernel_placement(&self, id: KernelId) -> (u32, u64, Option<(u64, u32)>) {
        let p = self.kernel_offsets[id as usize];
        let full_prog_va = self._program_buf.gpu_va + (p.program_offset as u64);
        let c2 = p
            .const2_offset
            .map(|off| (self.const2_buf.gpu_va + (off as u64), p.const2_len));
        (p.program_offset, full_prog_va, c2)
    }

    /// Allocate a write-combining / PCIe-coherent control, pushbuffer, or semaphore region.
    pub fn alloc_ctrl_buffer(&mut self, size: usize) -> Result<MappedGpuBuffer, SysError> {
        if let Some(ref drv) = self.dgpu_driver {
            return Self::alloc_dgpu_mapped(drv, &self.ctrl_va_pool, size, false);
        }
        let nvbuf = self.nvmap.alloc_buffer(size, 4096, CpuCachePolicy::WriteCombine)?;
        let (va, step) = self
            .ctrl_va_pool
            .lock()
            .unwrap()
            .alloc(nvbuf.size() as u64)?;
        match Self::map_fixed(
            self.as_fd.raw(),
            nvbuf,
            va,
            step,
            4096,
            false,
            Some(Arc::clone(&self.ctrl_va_pool)),
        ) {
            Ok(mapped) => Ok(mapped),
            Err(e) => {
                self.ctrl_va_pool.lock().unwrap().free(va, step);
                Err(e)
            }
        }
    }

    /// Allocate a unified data/QMD/weights/arena buffer (`DATA_REGION` on Tegra or HBM2 `VIDMEM`/Coherent `SYSMEM` on dGPU).
    pub fn alloc_data_buffer(
        &mut self,
        size: usize,
        policy: CpuCachePolicy,
        gpu_l2_cacheable: bool,
    ) -> Result<MappedGpuBuffer, SysError> {
        if let Some(ref drv) = self.dgpu_driver {
            return Self::alloc_dgpu_mapped(drv, &self.data_va_pool, size, gpu_l2_cacheable);
        }
        let big_pg = self.big_page_size;
        let nvbuf = self
            .nvmap
            .alloc_buffer(size.max(big_pg as usize), big_pg, policy)?;
        let (va, step) = self
            .data_va_pool
            .lock()
            .unwrap()
            .alloc(nvbuf.size() as u64)?;
        match Self::map_fixed(
            self.as_fd.raw(),
            nvbuf,
            va,
            step,
            big_pg,
            gpu_l2_cacheable,
            Some(Arc::clone(&self.data_va_pool)),
        ) {
            Ok(mapped) => Ok(mapped),
            Err(e) => {
                self.data_va_pool.lock().unwrap().free(va, step);
                Err(e)
            }
        }
    }

    /// Map an external `DMA-BUF` file descriptor (e.g., an NV12 video frame from `/dev/nvhost-nvdec`
    /// or V4L2 `VIDIOC_EXPBUF`) directly into the 40-bit GPU SMMU VA space (`0x02_0000_0000..` 4KB zone)
    /// with **zero pixel copy**.
    pub fn map_external_dmabuf(&mut self, dmabuf_fd: i32, size_bytes: usize) -> Result<u64, SysError> {
        let aligned = (size_bytes.max(4096) + 4095) & !4095;
        let (va, step) = self
            .small_data_va_pool
            .lock()
            .unwrap()
            .alloc(aligned as u64)?;
        let mut arg = AsMapBufferExArgs {
            flags: NVGPU_AS_MAP_BUFFER_FLAGS_FIXED_OFFSET
                | NVGPU_AS_MAP_BUFFER_FLAGS_DIRECT_KIND_CTRL
                | NVGPU_AS_MAP_BUFFER_FLAGS_CACHEABLE,
            compr_kind: -1,
            incompr_kind: 0,
            dmabuf_fd: dmabuf_fd as u32,
            page_size: 4096,
            buffer_offset: 0,
            mapping_size: aligned as u64,
            offset: va,
        };
        if let Err(e) = unsafe {
            sys_ioctl(
                self.as_fd.raw(),
                NVGPU_AS_IOCTL_MAP_BUFFER_EX,
                (&mut arg as *mut AsMapBufferExArgs) as usize,
                "NVGPU_AS_IOCTL_MAP_BUFFER_EX(external_dmabuf)",
            )
        } {
            self.small_data_va_pool.lock().unwrap().free(va, step);
            return Err(e);
        }
        self.external_va_map.lock().unwrap().insert(arg.offset, step);
        Ok(arg.offset)
    }

    pub fn unmap_gpu_va(&self, gpu_va: u64) -> Result<(), SysError> {
        let mut arg = AsUnmapBufferArgs { offset: gpu_va };
        let res = unsafe {
            sys_ioctl(
                self.as_fd.raw(),
                NVGPU_AS_IOCTL_UNMAP_BUFFER,
                (&mut arg as *mut AsUnmapBufferArgs) as usize,
                "NVGPU_AS_IOCTL_UNMAP_BUFFER",
            )
        };
        if let Some(step) = self.external_va_map.lock().unwrap().remove(&gpu_va) {
            self.small_data_va_pool.lock().unwrap().free(gpu_va, step);
        }
        res?;
        Ok(())
    }

    /// Flush and invalidate the GPU L2 (`LTC`) cache + FB write buffers to physical DRAM.
    /// Critical on non-IO-coherent Tegra SoCs (e.g., T210 `GM20B`) so all buffers can enable
    /// `NVGPU_AS_MAP_BUFFER_FLAGS_CACHEABLE` during GPU execution while guaranteeing coherent CPU reads.
    pub fn flush_gpu_l2(&self) -> Result<(), SysError> {
        if self.dgpu_driver.is_some() {
            return Ok(());
        }
        let mut arg = L2FbArgs {
            flags: 0x7, // l2_flush (1) | l2_invalidate (2) | fb_flush (4)
            reserved: 0,
        };
        unsafe {
            sys_ioctl(
                self.ctrl_fd.raw(),
                NVGPU_GPU_IOCTL_FLUSH_L2,
                (&mut arg as *mut L2FbArgs) as usize,
                "NVGPU_GPU_IOCTL_FLUSH_L2",
            )?;
        }
        Ok(())
    }

    /// Read the hardware channel error notifier page to diagnose any SM/MMU fault immediately.
    pub fn check_channel_error(&self) -> Option<NvgpuErrorNotification> {
        if self.err_notifier_buf.cpu_ptr().is_null() {
            return None;
        }
        self.err_notifier_buf.invalidate_range(0, 16);
        let notif = unsafe {
            core::ptr::read_volatile(
                self.err_notifier_buf.cpu_ptr() as *const NvgpuErrorNotification,
            )
        };
        if notif.status != 0 || notif.info32 != 0 {
            Some(notif)
        } else {
            None
        }
    }

    /// Submit a static Pushbuffer in **1 single GPFIFO kickoff** (or **0-syscall Volta `USERD` MMIO Doorbell**)
    /// and wait for hardware completion, returning measured end-to-end GPU execution time in nanoseconds.
    pub fn submit_pushbuffer(
        &self,
        pb_buf: &MappedGpuBuffer,
        word_len: u32,
        timeout_ms: u64,
    ) -> Result<u64, SysError> {
        pb_buf.buf.flush_range(0, (word_len as usize) * 4);
        memory_barrier_sy();

        if let Some(ref drv) = self.dgpu_driver {
            return drv.submit_pushbuffer_doorbell(
                pb_buf.gpu_va,
                word_len,
                self.ctrl_sem_buf.buf.cpu_ptr() as *mut u32,
                None,
                self._program_buf.buf.cpu_ptr() as *const u32,
                timeout_ms,
            );
        }

        let entry = GpFifoEntry::new(pb_buf.gpu_va, word_len);
        let use_sync_fence = (self.props.flags & NVGPU_GPU_FLAGS_SUPPORT_SYNC_FENCE_FDS) != 0;
        let flags = if use_sync_fence {
            NVGPU_SUBMIT_GPFIFO_FLAGS_HW_FORMAT
                | NVGPU_SUBMIT_GPFIFO_FLAGS_FENCE_GET
                | NVGPU_SUBMIT_GPFIFO_FLAGS_SYNC_FENCE
        } else {
            NVGPU_SUBMIT_GPFIFO_FLAGS_HW_FORMAT | NVGPU_SUBMIT_GPFIFO_FLAGS_FENCE_GET
        };

        let mut submit = SubmitGpfifoArgs {
            gpfifo: (&entry as *const GpFifoEntry) as u64,
            num_entries: 1,
            flags,
            fence: NvgpuFence::default(),
        };

        let t0 = monotonic_ns();
        unsafe {
            sys_ioctl(
                self.ch_fd.raw(),
                NVGPU_IOCTL_CHANNEL_SUBMIT_GPFIFO,
                (&mut submit as *mut SubmitGpfifoArgs) as usize,
                "NVGPU_IOCTL_CHANNEL_SUBMIT_GPFIFO",
            )?;
        }

        if use_sync_fence {
            let fence_fd = submit.fence.id as i32;
            let poll_res = sys_poll_in(fence_fd, timeout_ms);
            let _ = sys_close(fence_fd);
            poll_res?;
        }
        let elapsed_ns = monotonic_ns().saturating_sub(t0);

        if let Some(err) = self.check_channel_error() {
            let _ = err;
            return Err(SysError::new(
                5,
                "GPU hardware exception reported in channel error notifier (MMU/SM fault)",
            ));
        }

        if !self.props.supports_io_coherence() {
            let _ = self.flush_gpu_l2();
        }
        Ok(elapsed_ns)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn va_region_allocator_reclaims_and_coalesces_without_leak() {
        let base = 0x0f_0000_0000u64;
        let total = 1024 * 1024u64; // 1 MiB = 16 x 64 KiB pages
        let gran = 65536u64;
        let mut pool = VaRegionAllocator::new(base, total, gran);

        let (a_va, a_len) = pool.alloc(4096).unwrap();
        assert_eq!(a_va, base);
        assert_eq!(a_len, gran);

        let (b_va, b_len) = pool.alloc(140_000).unwrap();
        assert_eq!(b_va, base + gran);
        assert_eq!(b_len, 3 * gran);

        let (c_va, c_len) = pool.alloc(65536).unwrap();
        assert_eq!(c_va, base + 4 * gran);
        assert_eq!(c_len, gran);

        // Free middle block first, then first, then third -> must coalesce back to single 1 MiB block
        pool.free(b_va, b_len);
        pool.free(a_va, a_len);
        pool.free(c_va, c_len);
        assert_eq!(pool.total_free_bytes(), total);

        // Full region allocation must now succeed at `base`
        let (full_va, full_len) = pool.alloc(total).unwrap();
        assert_eq!(full_va, base);
        assert_eq!(full_len, total);
        assert!(pool.alloc(1).is_err());

        pool.free(full_va, full_len);

        // Stress 2,000 repeated alloc/free cycles far exceeding the 1 MiB region capacity
        for _ in 0..2000 {
            let (va, len) = pool.alloc(256 * 1024).unwrap();
            assert_eq!(va, base);
            pool.free(va, len);
        }
        assert_eq!(pool.total_free_bytes(), total);
    }
}
