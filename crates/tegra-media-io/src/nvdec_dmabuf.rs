//! Tegra NV12 `DMA-BUF` Zero-Copy Frame Ring & `/dev/nvhost-nvdec` / V4L2 M2M Interface.
//!
//! Keeps decoded NV12 (`Y` + interleaved `UV`) frames resident in physical LPDDR DRAM
//! via `DMA-BUF` descriptors mapped directly into the GPU's 40-bit SMMU address space,
//! guaranteeing **0 CPU pixel copies** between video decode and `nv12_patch_embed_kernel`.

use tegra_nvgpu_hal::syscall::{O_CLOEXEC, O_NONBLOCK, O_RDWR, SysError, iowr, sys_close, sys_ioctl, sys_open};
use tegra_nvgpu_hal::{CpuCachePolicy, NvMapBuffer, TegraGpuContext};

/// Linux V4L2 `VIDIOC_EXPBUF` (`_IOWR('V', 16, struct v4l2_exportbuffer)`) for exporting
/// V4L2 M2M NVDEC capture planes directly as Linux `DMA-BUF` file descriptors.
#[repr(C)]
pub struct V4l2ExportBuffer {
    pub buf_type: u32,
    pub index: u32,
    pub plane: u32,
    pub flags: u32,
    pub fd: i32,
    pub reserved: [u32; 11],
}

pub const VIDIOC_EXPBUF: u64 = iowr::<V4l2ExportBuffer>(b'V', 16);

/// Hardware NVDEC node topology discovered on the target Jetson board.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvdecHardwareStatus {
    pub has_nvhost_nvdec: bool,
    pub has_nvhost_vic: bool,
    pub has_v4l2_m2m_node: bool,
}

pub fn probe_nvdec_nodes() -> NvdecHardwareStatus {
    let check = |path: &[u8]| -> bool {
        match sys_open(path, O_RDWR | O_CLOEXEC | O_NONBLOCK) {
            Ok(fd) => {
                let _ = sys_close(fd);
                true
            }
            Err(_) => false,
        }
    };
    NvdecHardwareStatus {
        has_nvhost_nvdec: check(b"/dev/nvhost-nvdec\0"),
        has_nvhost_vic: check(b"/dev/nvhost-vic\0"),
        has_v4l2_m2m_node: check(b"/dev/nvhost-nvdec-v4l2\0") || check(b"/dev/video0\0"),
    }
}

/// Export a V4L2 capture queue plane as a zero-copy `DMA-BUF` file descriptor.
pub fn v4l2_export_dmabuf(v4l2_fd: i32, buf_type: u32, index: u32, plane: u32) -> Result<i32, SysError> {
    let mut exp = V4l2ExportBuffer {
        buf_type,
        index,
        plane,
        flags: O_RDWR | O_CLOEXEC,
        fd: -1,
        reserved: [0; 11],
    };
    unsafe {
        sys_ioctl(
            v4l2_fd,
            VIDIOC_EXPBUF,
            (&mut exp as *mut V4l2ExportBuffer) as usize,
            "VIDIOC_EXPBUF",
        )?;
    }
    Ok(exp.fd)
}

/// Zero-copy NV12 frame descriptor residing in unified physical memory and mapped into GPU SMMU VA.
#[derive(Clone, Copy, Debug)]
pub struct Nv12DmaBufFrameDesc {
    pub slot_index: usize,
    pub dmabuf_fd: i32,
    pub nvmap_handle: u32,
    pub base_gpu_va: u64,
    pub y_plane_va: u64,
    pub uv_plane_va: u64,
    pub width: u32,
    pub height: u32,
    pub y_stride: u32,
    pub uv_stride: u32,
    pub total_bytes: usize,
    pub pts_us: u64,
}

struct FrameSlot {
    nvmap_buf: NvMapBuffer,
    gpu_va: u64,
    desc: Nv12DmaBufFrameDesc,
}

/// Pre-mapped N-slot NV12 `DMA-BUF` Ring Buffer shared between NVDEC and the GPU SMMU.
///
/// Every slot is allocated as a physical `DMA-BUF` via `/dev/nvmap` and mapped via
/// `TegraGpuContext::map_external_dmabuf` at initialization time so per-frame
/// SMMU page-table modification overhead is **zero**.
pub struct ZeroCopyNv12FrameRing {
    slots: Vec<FrameSlot>,
}

impl ZeroCopyNv12FrameRing {
    pub fn allocate(
        gpu: &mut TegraGpuContext,
        num_slots: usize,
        width: u32,
        height: u32,
    ) -> Result<Self, SysError> {
        assert!(num_slots >= 1 && width >= 2 && height >= 2);
        assert_eq!(width % 2, 0, "NV12 width must be even");
        assert_eq!(height % 2, 0, "NV12 height must be even");

        // 256-byte pitch alignment matches Tegra VIC / NVDEC surface pitch requirements
        let y_stride = (width + 255) & !255;
        let uv_stride = y_stride;
        let y_bytes = (y_stride * height) as usize;
        let uv_bytes = (uv_stride * (height / 2)) as usize;
        let total_bytes = (y_bytes + uv_bytes + 4095) & !4095;

        let mut slots: Vec<FrameSlot> = Vec::with_capacity(num_slots);
        for idx in 0..num_slots {
            let nvmap_buf = match gpu
                .nvmap
                .alloc_buffer(total_bytes, 4096, CpuCachePolicy::WriteCombine)
            {
                Ok(b) => b,
                Err(e) => {
                    for s in slots {
                        let _ = gpu.unmap_gpu_va(s.gpu_va);
                    }
                    return Err(e);
                }
            };
            let dmabuf_fd = nvmap_buf.dmabuf_fd();
            // Exercise the exact external DMA-BUF -> SMMU GPU VA zero-copy import path!
            let gpu_va = match gpu.map_external_dmabuf(dmabuf_fd, nvmap_buf.size()) {
                Ok(va) => va,
                Err(e) => {
                    for s in slots {
                        let _ = gpu.unmap_gpu_va(s.gpu_va);
                    }
                    return Err(e);
                }
            };
            let desc = Nv12DmaBufFrameDesc {
                slot_index: idx,
                dmabuf_fd,
                nvmap_handle: nvmap_buf.handle(),
                base_gpu_va: gpu_va,
                y_plane_va: gpu_va,
                uv_plane_va: gpu_va + (y_bytes as u64),
                width,
                height,
                y_stride,
                uv_stride,
                total_bytes: nvmap_buf.size(),
                pts_us: 0,
            };
            slots.push(FrameSlot {
                nvmap_buf,
                gpu_va,
                desc,
            });
        }

        Ok(Self { slots })
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    pub fn slot_desc(&self, slot: usize) -> Nv12DmaBufFrameDesc {
        self.slots[slot].desc
    }

    /// Populate a synthetic deterministic NV12 test pattern directly into the `DMA-BUF`
    /// physical memory of `slot` (used by `uncuda` to validate end-to-end
    /// NV12 `DMA-BUF` -> SMMU -> `nv12_patch_embed_kernel` without external RTSP cameras).
    pub fn fill_deterministic_nv12_pattern(&mut self, slot: usize, seed: u32) {
        let s = &mut self.slots[slot];
        let desc = s.desc;
        let y_bytes = (desc.y_stride * desc.height) as usize;
        let raw = s.nvmap_buf.as_mut_slice();

        for y in 0..desc.height {
            let row_off = (y * desc.y_stride) as usize;
            for x in 0..desc.width {
                let v = ((x.wrapping_mul(17) ^ y.wrapping_mul(31)).wrapping_add(seed * 13) & 0xff)
                    as u8;
                raw[row_off + (x as usize)] = v;
            }
        }
        for uvy in 0..(desc.height / 2) {
            let row_off = y_bytes + (uvy * desc.uv_stride) as usize;
            for uvx in (0..desc.width).step_by(2) {
                let u = ((uvx.wrapping_mul(7).wrapping_add(uvy * 19).wrapping_add(seed * 5))
                    & 0xff) as u8;
                let v = ((uvx.wrapping_mul(11).wrapping_add(uvy * 23).wrapping_add(seed * 9))
                    & 0xff) as u8;
                raw[row_off + (uvx as usize)] = u;
                raw[row_off + (uvx as usize) + 1] = v;
            }
        }
        s.nvmap_buf.flush_cpu_writes();
    }

    /// Read an immutable view of a slot's Y and UV planes (for CPU golden verification).
    pub fn planes(&self, slot: usize) -> (&[u8], &[u8], Nv12DmaBufFrameDesc) {
        let s = &self.slots[slot];
        let desc = s.desc;
        let y_bytes = (desc.y_stride * desc.height) as usize;
        let uv_bytes = (desc.uv_stride * (desc.height / 2)) as usize;
        let slice = s.nvmap_buf.as_slice();
        (&slice[..y_bytes], &slice[y_bytes..y_bytes + uv_bytes], desc)
    }

    pub fn release(self, gpu: &TegraGpuContext) {
        for s in self.slots {
            let _ = gpu.unmap_gpu_va(s.gpu_va);
        }
    }
}
