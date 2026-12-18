//! Tegra `/dev/nvmap` Unified Physical Memory & `DMA-BUF` Allocator.
//!
//! Directly speaks `include/uapi/linux/nvmap.h` ioctls to `/dev/nvmap`:
//! - Allocates physically-backed / IOVMM SMMU pages shared between CPU, GPU, and NVDEC;
//! - Exports/imports standard Linux `DMA-BUF` file descriptors for zero-copy V4L2/NVDEC sharing;
//! - Maps buffers into CPU userspace with explicit cache maintenance (`WB`, `INV`, `WB_INV`)
//!   or uncached `WriteCombine` semantics.

use crate::dgpu_rm_uvm::{DgpuUnifiedAllocation, dgpu_live_allocated_bytes, dgpu_peak_allocated_bytes};
use crate::syscall::{
    MAP_SHARED, O_CLOEXEC, O_RDWR, PROT_READ, PROT_WRITE, SysError, io, ior, iow, iowr,
    memory_barrier_sy, sys_close, sys_ioctl, sys_mmap, sys_munmap, sys_open,
};
use core::sync::atomic::{AtomicUsize, Ordering};

static NVMAP_LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static NVMAP_PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

const NVMAP_IOC_MAGIC: u8 = b'N';

pub const NVMAP_HEAP_IOVMM: u32 = 1 << 30;
pub const NVMAP_HANDLE_UNCACHEABLE: u32 = 0;
pub const NVMAP_HANDLE_WRITE_COMBINE: u32 = 1;
pub const NVMAP_HANDLE_INNER_CACHEABLE: u32 = 2;
pub const NVMAP_HANDLE_CACHEABLE: u32 = 3;

pub const NVMAP_CACHE_OP_WB: i32 = 0;
pub const NVMAP_CACHE_OP_INV: i32 = 1;
pub const NVMAP_CACHE_OP_WB_INV: i32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuCachePolicy {
    /// Uncached write-combining (`NVMAP_HANDLE_WRITE_COMBINE`).
    /// Ideal for Pushbuffers, QMDs, Semaphores, and Top-K unified output pages on T210/T186
    /// where CPU<->GPU hardware I/O coherency is absent.
    WriteCombine,
    /// CPU L1/L2 cached (`NVMAP_HANDLE_INNER_CACHEABLE`), paired with explicit `cache_op`.
    InnerCacheable,
}

impl CpuCachePolicy {
    pub const fn nvmap_flags(self) -> u32 {
        match self {
            Self::WriteCombine => NVMAP_HANDLE_WRITE_COMBINE,
            Self::InnerCacheable => NVMAP_HANDLE_INNER_CACHEABLE,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvMapCreateHandle {
    size_or_fd: u32,
    handle: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvMapAllocHandle {
    handle: u32,
    heap_mask: u32,
    flags: u32,
    align: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvMapMapCaller {
    handle: u32,
    offset: u32,
    length: u32,
    flags: u32,
    addr: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvMapCacheOp {
    addr: usize,
    handle: u32,
    len: u32,
    op: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvMapAvailableHeaps {
    heaps: u64,
}

const NVMAP_IOC_CREATE: u64 = iowr::<NvMapCreateHandle>(NVMAP_IOC_MAGIC, 0);
const NVMAP_IOC_ALLOC: u64 = iow::<NvMapAllocHandle>(NVMAP_IOC_MAGIC, 3);
const NVMAP_IOC_FREE: u64 = io(NVMAP_IOC_MAGIC, 4);
const NVMAP_IOC_MMAP: u64 = iowr::<NvMapMapCaller>(NVMAP_IOC_MAGIC, 5);
const NVMAP_IOC_CACHE: u64 = iow::<NvMapCacheOp>(NVMAP_IOC_MAGIC, 12);
const NVMAP_IOC_GET_FD: u64 = iowr::<NvMapCreateHandle>(NVMAP_IOC_MAGIC, 15);
const NVMAP_IOC_FROM_FD: u64 = iowr::<NvMapCreateHandle>(NVMAP_IOC_MAGIC, 16);
const NVMAP_IOC_GET_AVAILABLE_HEAPS: u64 = ior::<NvMapAvailableHeaps>(NVMAP_IOC_MAGIC, 25);

/// Client handle to `/dev/nvmap`.
pub struct NvMapClient {
    fd: i32,
}

impl NvMapClient {
    pub fn open() -> Result<Self, SysError> {
        match sys_open(b"/dev/nvmap\0", O_RDWR | O_CLOEXEC) {
            Ok(fd) => Ok(Self { fd }),
            Err(nvmap_err) => {
                // On discrete NVIDIA dGPUs (e.g., Tesla V100 `/dev/nvidiactl` + `/dev/nvidia-uvm`),
                // memory is allocated via `DgpuRmUvmDriver` rather than Tegra `/dev/nvmap`.
                if let Ok(ctl_fd) = sys_open(b"/dev/nvidiactl\0", O_RDWR | O_CLOEXEC) {
                    let _ = sys_close(ctl_fd);
                    Ok(Self { fd: -1 })
                } else {
                    Err(nvmap_err)
                }
            }
        }
    }

    pub const fn raw_fd(&self) -> i32 {
        self.fd
    }

    /// Exact physical DRAM / HBM2+Sysmem bytes currently allocated in this process.
    pub fn live_allocated_bytes(&self) -> usize {
        if self.fd < 0 {
            dgpu_live_allocated_bytes()
        } else {
            NVMAP_LIVE_BYTES.load(Ordering::Relaxed)
        }
    }

    /// Peak physical DRAM / HBM2+Sysmem bytes simultaneously allocated in this process.
    pub fn peak_allocated_bytes(&self) -> usize {
        if self.fd < 0 {
            dgpu_peak_allocated_bytes()
        } else {
            NVMAP_PEAK_BYTES.load(Ordering::Relaxed)
        }
    }

    pub fn available_heaps(&self) -> Result<u64, SysError> {
        if self.fd < 0 {
            return Ok(0);
        }
        let mut arg = NvMapAvailableHeaps::default();
        unsafe {
            sys_ioctl(
                self.fd,
                NVMAP_IOC_GET_AVAILABLE_HEAPS,
                (&mut arg as *mut NvMapAvailableHeaps) as usize,
                "NVMAP_IOC_GET_AVAILABLE_HEAPS",
            )?;
        }
        Ok(arg.heaps)
    }

    /// Allocate a unified physical memory buffer of `size` bytes (rounded up to `align`),
    /// export its `DMA-BUF` fd, and map it into CPU virtual memory.
    pub fn alloc_buffer(
        &self,
        size: usize,
        align: u32,
        policy: CpuCachePolicy,
    ) -> Result<NvMapBuffer, SysError> {
        let page_align = align.max(4096) as usize;
        let aligned_size = (size.max(page_align) + page_align - 1) & !(page_align - 1);
        if aligned_size > (u32::MAX as usize) {
            return Err(SysError::new(22, "nvmap allocation > 4GiB unsupported via CREATE32"));
        }

        let mut create = NvMapCreateHandle {
            size_or_fd: aligned_size as u32,
            handle: 0,
        };
        unsafe {
            sys_ioctl(
                self.fd,
                NVMAP_IOC_CREATE,
                (&mut create as *mut NvMapCreateHandle) as usize,
                "NVMAP_IOC_CREATE",
            )?;
        }
        let handle = create.handle;

        let mut alloc = NvMapAllocHandle {
            handle,
            heap_mask: NVMAP_HEAP_IOVMM,
            flags: policy.nvmap_flags() | (0x0900 << 16),
            align: page_align as u32,
        };
        if let Err(e) = unsafe {
            sys_ioctl(
                self.fd,
                NVMAP_IOC_ALLOC,
                (&mut alloc as *mut NvMapAllocHandle) as usize,
                "NVMAP_IOC_ALLOC",
            )
        } {
            let _ = unsafe { sys_ioctl(self.fd, NVMAP_IOC_FREE, handle as usize, "NVMAP_IOC_FREE") };
            return Err(e);
        }

        // Export explicit DMA-BUF fd for SMMU / V4L2 / NVDEC interoperability
        let mut get_fd = NvMapCreateHandle {
            size_or_fd: 0,
            handle,
        };
        let (dmabuf_fd, owns_separate_dmabuf) = match unsafe {
            sys_ioctl(
                self.fd,
                NVMAP_IOC_GET_FD,
                (&mut get_fd as *mut NvMapCreateHandle) as usize,
                "NVMAP_IOC_GET_FD",
            )
        } {
            Ok(_) => (get_fd.size_or_fd as i32, (get_fd.size_or_fd as u32) != handle),
            Err(_) => (handle as i32, false),
        };

        // Map into CPU virtual memory: try direct DMA-BUF mmap first, fall back to nvmap fd + NVMAP_IOC_MMAP
        let cpu_ptr = match unsafe {
            sys_mmap(
                aligned_size,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                dmabuf_fd,
                0,
            )
        } {
            Ok(ptr) => ptr,
            Err(_) => {
                let ptr = unsafe {
                    sys_mmap(aligned_size, PROT_READ | PROT_WRITE, MAP_SHARED, self.fd, 0)?
                };
                let mut caller = NvMapMapCaller {
                    handle,
                    offset: 0,
                    length: aligned_size as u32,
                    flags: policy.nvmap_flags(),
                    addr: ptr as usize,
                };
                if let Err(e) = unsafe {
                    sys_ioctl(
                        self.fd,
                        NVMAP_IOC_MMAP,
                        (&mut caller as *mut NvMapMapCaller) as usize,
                        "NVMAP_IOC_MMAP",
                    )
                } {
                    let _ = unsafe { sys_munmap(ptr, aligned_size) };
                    if owns_separate_dmabuf {
                        let _ = sys_close(dmabuf_fd);
                    }
                    let _ = unsafe {
                        sys_ioctl(self.fd, NVMAP_IOC_FREE, handle as usize, "NVMAP_IOC_FREE")
                    };
                    return Err(e);
                }
                ptr
            }
        };

        // Zero-initialize buffer so QMDs, constant banks, and semaphores start clean
        unsafe {
            core::ptr::write_bytes(cpu_ptr, 0, aligned_size);
        }
        let new_live = NVMAP_LIVE_BYTES.fetch_add(aligned_size, Ordering::Relaxed) + aligned_size;
        NVMAP_PEAK_BYTES.fetch_max(new_live, Ordering::Relaxed);
        let buf = NvMapBuffer {
            nvmap_fd: self.fd,
            handle,
            dmabuf_fd,
            owns_separate_dmabuf,
            owns_handle: true,
            cpu_ptr,
            size: aligned_size,
            policy,
            dgpu_alloc: None,
        };
        buf.flush_cpu_writes();
        Ok(buf)
    }

    /// Import an external Linux `DMA-BUF` file descriptor (e.g. from V4L2 `VIDIOC_EXPBUF`
    /// or `/dev/nvhost-nvdec`) into `nvmap` without copying a single pixel.
    pub fn import_dmabuf_fd(&self, external_dmabuf_fd: i32, size: usize) -> Result<u32, SysError> {
        let mut arg = NvMapCreateHandle {
            size_or_fd: external_dmabuf_fd as u32,
            handle: 0,
        };
        unsafe {
            sys_ioctl(
                self.fd,
                NVMAP_IOC_FROM_FD,
                (&mut arg as *mut NvMapCreateHandle) as usize,
                "NVMAP_IOC_FROM_FD",
            )?;
        }
        let _ = size;
        Ok(arg.handle)
    }
}

impl Drop for NvMapClient {
    fn drop(&mut self) {
        if self.fd >= 0 {
            let _ = sys_close(self.fd);
        }
    }
}

/// A unified physical memory buffer shared zero-copy between CPU and GPU SMMU / GMMU.
pub struct NvMapBuffer {
    nvmap_fd: i32,
    handle: u32,
    dmabuf_fd: i32,
    owns_separate_dmabuf: bool,
    owns_handle: bool,
    cpu_ptr: *mut u8,
    size: usize,
    policy: CpuCachePolicy,
    dgpu_alloc: Option<DgpuUnifiedAllocation>,
}

// Safety: represents an exclusive owned unified physical memory region.
unsafe impl Send for NvMapBuffer {}
unsafe impl Sync for NvMapBuffer {}

impl NvMapBuffer {
    /// Wrap a discrete NVIDIA dGPU RM+UVM buffer (`VIDMEM` via BAR1 or PCIe-coherent `SYSMEM`).
    pub fn from_dgpu_allocation(alloc: DgpuUnifiedAllocation) -> Self {
        let cpu_ptr = alloc.cpu_ptr;
        let size = alloc.alloc_size;
        Self {
            nvmap_fd: -1,
            handle: alloc.h_memory,
            dmabuf_fd: -1,
            owns_separate_dmabuf: false,
            owns_handle: false,
            cpu_ptr,
            size,
            policy: CpuCachePolicy::WriteCombine,
            dgpu_alloc: Some(alloc),
        }
    }

    /// Create an empty placeholder `NvMapBuffer` (used for unused Tegra-only fields on dGPU).
    pub const fn empty_placeholder() -> Self {
        Self {
            nvmap_fd: -1,
            handle: 0,
            dmabuf_fd: -1,
            owns_separate_dmabuf: false,
            owns_handle: false,
            cpu_ptr: core::ptr::null_mut(),
            size: 0,
            policy: CpuCachePolicy::WriteCombine,
            dgpu_alloc: None,
        }
    }

    pub fn teardown_dgpu_if_any(&mut self) {
        if let Some(mut dgpu) = self.dgpu_alloc.take() {
            dgpu.teardown();
            self.cpu_ptr = core::ptr::null_mut();
            self.size = 0;
        }
    }

    #[inline]
    pub const fn handle(&self) -> u32 {
        self.handle
    }

    #[inline]
    pub const fn dmabuf_fd(&self) -> i32 {
        self.dmabuf_fd
    }

    #[inline]
    pub const fn size(&self) -> usize {
        self.size
    }

    #[inline]
    pub const fn cpu_ptr(&self) -> *mut u8 {
        self.cpu_ptr
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.cpu_ptr, self.size) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { core::slice::from_raw_parts_mut(self.cpu_ptr, self.size) }
    }

    /// Write raw bytes at `offset` and flush write-combining / CPU cache lines to DRAM.
    pub fn write_bytes(&mut self, offset: usize, src: &[u8]) {
        assert!(offset + src.len() <= self.size, "NvMapBuffer write out of bounds");
        unsafe {
            core::ptr::copy_nonoverlapping(src.as_ptr(), self.cpu_ptr.add(offset), src.len());
        }
        self.flush_range(offset, src.len());
    }

    /// Write a `#[repr(C)]` `Copy` value at `offset`.
    pub fn write_pod<T: Copy>(&mut self, offset: usize, val: &T) {
        let bytes = unsafe {
            core::slice::from_raw_parts((val as *const T) as *const u8, core::mem::size_of::<T>())
        };
        self.write_bytes(offset, bytes);
    }

    /// Read a volatile `u32` directly from unified physical memory (e.g. hardware completion semaphore).
    pub fn read_volatile_u32(&self, offset: usize) -> u32 {
        assert!(offset + 4 <= self.size && (offset & 3) == 0);
        self.invalidate_range(offset, 4);
        unsafe { core::ptr::read_volatile(self.cpu_ptr.add(offset) as *const u32) }
    }

    pub fn write_volatile_u32(&mut self, offset: usize, val: u32) {
        assert!(offset + 4 <= self.size && (offset & 3) == 0);
        unsafe { core::ptr::write_volatile(self.cpu_ptr.add(offset) as *mut u32, val) };
        self.flush_range(offset, 4);
    }

    pub fn flush_cpu_writes(&self) {
        self.flush_range(0, self.size);
    }

    pub fn invalidate_cpu_cache(&self) {
        self.invalidate_range(0, self.size);
    }

    pub fn flush_range(&self, offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        if self.policy == CpuCachePolicy::InnerCacheable {
            let mut op = NvMapCacheOp {
                addr: (self.cpu_ptr as usize) + offset,
                handle: self.handle,
                len: len as u32,
                op: NVMAP_CACHE_OP_WB,
            };
            let _ = unsafe {
                sys_ioctl(
                    self.nvmap_fd,
                    NVMAP_IOC_CACHE,
                    (&mut op as *mut NvMapCacheOp) as usize,
                    "NVMAP_IOC_CACHE(WB)",
                )
            };
        }
        memory_barrier_sy();
    }

    pub fn invalidate_range(&self, offset: usize, len: usize) {
        if len == 0 {
            return;
        }
        memory_barrier_sy();
        if self.policy == CpuCachePolicy::InnerCacheable {
            let mut op = NvMapCacheOp {
                addr: (self.cpu_ptr as usize) + offset,
                handle: self.handle,
                len: len as u32,
                op: NVMAP_CACHE_OP_INV,
            };
            let _ = unsafe {
                sys_ioctl(
                    self.nvmap_fd,
                    NVMAP_IOC_CACHE,
                    (&mut op as *mut NvMapCacheOp) as usize,
                    "NVMAP_IOC_CACHE(INV)",
                )
            };
        }
    }
}

impl Drop for NvMapBuffer {
    fn drop(&mut self) {
        if let Some(mut dgpu) = self.dgpu_alloc.take() {
            dgpu.teardown();
            return;
        }
        if !self.cpu_ptr.is_null() && self.size > 0 {
            let _ = unsafe { sys_munmap(self.cpu_ptr, self.size) };
        }
        if self.owns_separate_dmabuf && self.dmabuf_fd >= 0 {
            let _ = sys_close(self.dmabuf_fd);
        }
        if self.owns_handle && self.nvmap_fd >= 0 {
            NVMAP_LIVE_BYTES.fetch_sub(self.size, Ordering::Relaxed);
            let _ = unsafe {
                sys_ioctl(
                    self.nvmap_fd,
                    NVMAP_IOC_FREE,
                    self.handle as usize,
                    "NVMAP_IOC_FREE",
                )
            };
        }
    }
}
