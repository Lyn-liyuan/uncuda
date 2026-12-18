//! Pure-Rust Zero-`libc`, Zero-`libcuda.so` Discrete NVIDIA dGPU (`RM` + `UVM`) Compute Driver.
//!
//! Speaks directly to `/dev/nvidiactl`, `/dev/nvidia<N>`, and `/dev/nvidia-uvm` via raw Linux
//! syscalls (`syscall` on `x86_64`, `svc #0` on `aarch64`), verified against NVIDIA UNIX
//! Kernel Module `530.41.03` on **Tesla V100-DGXS-16GB (`GV100`, `sm_70`)**:
//! - Enumerates PCIe/NVLink GPUs (`NV_ESC_CARD_INFO`), attaches selected GPU (`UNCUDA_GPU_INDEX`),
//!   and queries hardware architecture, SM version, GPC/TPC topology, L2/HBM2 sizes, and UUID;
//! - Creates a 49-bit Volta Unified Virtual Address Space (`FERMI_VASPACE_A = 0x90F1`) bound to
//!   `/dev/nvidia-uvm` (`UVM_REGISTER_GPU` + `UVM_REGISTER_GPU_VASPACE`);
//! - Allocates 900 GB/s HBM2 `VIDMEM` (CPU-mapped via BAR1 + GPU-mapped at identical 64-bit VA)
//!   for stripped Bare-SASS code, packed `.rfdw` weights, `QMD v02.02`/`c[0x0]` descriptors, and
//!   activation `Arena`, plus PCIe-coherent `SYSMEM` for `GPFIFO`, Pushbuffers, `USERD`,
//!   completion semaphores, and unified I/O buffers;
//! - Instantiates `KEPLER_CHANNEL_GROUP_A (0xA06C)` + `VOLTA_CHANNEL_GPFIFO_A (0xC36F)` +
//!   `VOLTA_COMPUTE_A (0xC3C0)` + `VOLTA_USERMODE_A (0xC361)` BAR0 MMIO Doorbell, enabling
//!   **0-syscall userspace command submission** (`USERD.GPPut` + `work_submit_token` doorbell).

use crate::nvgpu::GpuCharacteristics;
use crate::pushbuffer::GpFifoEntry;
use crate::qmd::CLASS_VOLTA_COMPUTE_A;
use crate::syscall::{
    MAP_ANONYMOUS, MAP_FIXED, MAP_PRIVATE, MAP_SHARED, O_CLOEXEC, O_RDWR, PROT_NONE, PROT_READ,
    PROT_WRITE, SysError, iowr, memory_barrier_sy, monotonic_ns, sys_close, sys_ioctl, sys_mmap,
    sys_mmap_at, sys_munmap, sys_nanosleep_us, sys_open,
};
use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;

static DGPU_LIVE_BYTES: AtomicUsize = AtomicUsize::new(0);
static DGPU_PEAK_BYTES: AtomicUsize = AtomicUsize::new(0);

pub fn dgpu_live_allocated_bytes() -> usize {
    DGPU_LIVE_BYTES.load(Ordering::Relaxed)
}

pub fn dgpu_peak_allocated_bytes() -> usize {
    DGPU_PEAK_BYTES.load(Ordering::Relaxed)
}

const NV_IOCTL_MAGIC: u8 = b'F';
const NV_ESC_CARD_INFO: u8 = 200;
const NV_ESC_REGISTER_FD: u8 = 201;
const NV_ESC_SYS_PARAMS: u8 = 214;

const NV_ESC_RM_FREE: u8 = 0x29;
const NV_ESC_RM_CONTROL: u8 = 0x2a;
const NV_ESC_RM_ALLOC: u8 = 0x2b;
const NV_ESC_RM_VID_HEAP_CONTROL: u8 = 0x4a;
const NV_ESC_RM_MAP_MEMORY: u8 = 0x4e;
const NV_ESC_RM_UNMAP_MEMORY: u8 = 0x4f;
const NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO: u8 = 0x5e;

// RM Object Classes
const NV01_ROOT_CLIENT: u32 = 0x0000_0041;
const NV01_DEVICE_0: u32 = 0x0000_0080;
const NV20_SUBDEVICE_0: u32 = 0x0000_2080;
const FERMI_CONTEXT_SHARE_A: u32 = 0x0000_9067;
const FERMI_VASPACE_A: u32 = 0x0000_90f1;
const KEPLER_CHANNEL_GROUP_A: u32 = 0x0000_a06c;
const VOLTA_USERMODE_A: u32 = 0x0000_c361;
const VOLTA_CHANNEL_GPFIFO_A: u32 = 0x0000_c36f;
const VOLTA_DMA_COPY_A: u32 = 0x0000_c3b5;

// RM Control Commands
const NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2: u32 = 0x0000_0202;
const NV0000_CTRL_CMD_GPU_ATTACH_IDS: u32 = 0x0000_0214;
const NV0000_CTRL_CMD_OS_UNIX_EXPORT_OBJECT_TO_FD: u32 = 0x0000_0d01;
const NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING: u32 = 0x2080_0111;
const NV2080_CTRL_CMD_GPU_GET_GID_INFO: u32 = 0x2080_014a;
const NV2080_CTRL_CMD_FB_GET_INFO_V2: u32 = 0x2080_1303;
const NV2080_CTRL_CMD_MC_GET_ARCH_INFO: u32 = 0x2080_1701;
const NVA06C_CTRL_CMD_GPFIFO_SCHEDULE: u32 = 0xa06c_0101;
const NVC36F_CTRL_GPFIFO_SCHEDULE: u32 = 0xc36f_0101;
const NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN: u32 = 0xc36f_0108;

// UVM Raw Ioctl Numbers (`nvidia-uvm/uvm_linux_ioctl.h` & `uvm_ioctl.h`)
const UVM_INITIALIZE: u64 = 0x3000_0001;
const UVM_GET_GPU_UUID_TABLE: u64 = 20;
const UVM_CREATE_RANGE_GROUP: u64 = 23;
const UVM_REGISTER_GPU_VASPACE: u64 = 25;
const UVM_UNREGISTER_GPU_VASPACE: u64 = 26;
const UVM_REGISTER_CHANNEL: u64 = 27;
const UVM_UNREGISTER_CHANNEL: u64 = 28;
const UVM_MAP_EXTERNAL_ALLOCATION: u64 = 33;
const UVM_FREE: u64 = 34;
const UVM_REGISTER_GPU: u64 = 37;
const UVM_UNREGISTER_GPU: u64 = 38;
const UVM_CREATE_EXTERNAL_RANGE: u64 = 73;

// Fixed Volta 64-bit Unified Virtual Address Windows (`< 40-bit` so GPFIFO `GET_HI[7:0]` is exact)
pub const VOLTA_UVA_ARENA_BASE: u64 = 0x0000_0002_0000_0000; // 8 GiB
pub const VOLTA_UVA_ARENA_SIZE: u64 = 0x0000_0000_8000_0000; // 2 GiB contiguous 2MiB-aligned pool
pub const VOLTA_SHARED_MEM_WINDOW_BASE: u64 = 0x0000_000d_0000_0000;
pub const VOLTA_LOCAL_MEM_WINDOW_BASE: u64 = 0x0000_000c_0000_0000;

// `VoltaAControlGPFifo` (`USERD`) & `VOLTA_USERMODE_A` MMIO offsets (`clc36f.h` / `clc361.h`)
const USERD_GP_PUT_OFFSET: usize = 0x8c;
const USERMODE_NOTIFY_CHANNEL_PENDING_OFFSET: usize = 0x90;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvPciInfo {
    domain: u32,
    bus: u8,
    slot: u8,
    function: u8,
    _pad0: u8,
    vendor_id: u16,
    device_id: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvIoctlCardInfo {
    valid: u8,
    _pad0: [u8; 3],
    pci_info: NvPciInfo,
    gpu_id: u32,
    interrupt_line: u16,
    _pad1: u16,
    reg_address: u64,
    reg_size: u64,
    fb_address: u64,
    fb_size: u64,
    minor_number: u32,
    dev_name: [u8; 10],
    _pad2: u16,
}

impl Default for NvIoctlCardInfo {
    fn default() -> Self {
        unsafe { core::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvCardInfoTable {
    cards: [NvIoctlCardInfo; 32],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvIoctlSysParams {
    memblock_size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvOs21Params {
    h_root: u32,
    h_object_parent: u32,
    h_object_new: u32,
    h_class: u32,
    p_alloc_parms: u64,
    params_size: u32,
    status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvOs64Params {
    h_root: u32,
    h_object_parent: u32,
    h_object_new: u32,
    h_class: u32,
    p_alloc_parms: u64,
    p_rights_requested: u64,
    flags: u32,
    status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvOs54Params {
    h_client: u32,
    h_object: u32,
    cmd: u32,
    flags: u32,
    params: u64,
    params_size: u32,
    status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvOs00Params {
    h_root: u32,
    h_object_parent: u32,
    h_object_old: u32,
    status: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NvOs32Params {
    words: [u32; 46], // 184 bytes exact (`0xc0b8464a`)
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvOs33Params {
    h_client: u32,
    h_device: u32,
    h_memory: u32,
    _pad0: u32,
    offset: u64,
    length: u64,
    p_linear_address: u64,
    status: u32,
    flags: u32,
    fd: i32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvOs34Params {
    h_client: u32,
    h_device: u32,
    h_memory: u32,
    _pad0: u32,
    p_linear_address: u64,
    status: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvOs56Params {
    h_client: u32,
    h_device: u32,
    h_memory: u32,
    _pad0: u32,
    p_old_cpu_address: u64,
    p_new_cpu_address: u64,
    status: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NvChannelGpfifoAllocParams {
    h_object_error: u32,
    h_object_buffer: u32,
    gp_fifo_offset: u64,
    gp_fifo_entries: u32,
    flags: u32,
    h_context_share: u32,
    h_vaspace: u32,
    h_userd_memory: [u32; 8],
    userd_offset: [u64; 8],
    engine_type: u32,
    cid: u32,
    sub_device_id: u32,
    h_object_ecc_error: u32,
    _tail: [u64; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UvmInitializeParams {
    flags: u64,
    rm_status: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UvmCreateRangeGroupParams {
    range_group_id: u64,
    rm_status: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UvmRegisterGpuParams {
    gpu_uuid: [u8; 16],
    numa_enabled: u8,
    _pad0: [u8; 3],
    numa_node_id: i32,
    rm_ctrl_fd: i32,
    h_client: u32,
    h_smc_part_ref: u32,
    rm_status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UvmUnregisterGpuParams {
    gpu_uuid: [u8; 16],
    rm_status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UvmRegisterGpuVaspaceParams {
    gpu_uuid: [u8; 16],
    rm_ctrl_fd: i32,
    h_client: u32,
    h_vaspace: u32,
    rm_status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UvmRegisterChannelParams {
    gpu_uuid: [u8; 16],
    rm_ctrl_fd: i32,
    h_client: u32,
    h_channel: u32,
    base: u64,
    length: u64,
    rm_status: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UvmUnregisterChannelParams {
    gpu_uuid: [u8; 16],
    h_client: u32,
    h_channel: u32,
    rm_status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UvmCreateExternalRangeParams {
    base: u64,
    length: u64,
    rm_status: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UvmGpuMappingAttributes {
    gpu_uuid: [u8; 16],
    gpu_mapping_type: u32,
    gpu_caching_type: u32,
    gpu_format_type: u32,
    gpu_element_bits: u32,
    gpu_compression_type: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UvmMapExternalAllocationParams {
    base: u64,
    length: u64,
    offset: u64,
    per_gpu_attrs: [UvmGpuMappingAttributes; 32],
    gpu_attrs_count: u64,
    rm_ctrl_fd: i32,
    h_client: u32,
    h_memory: u32,
    rm_status: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct UvmFreeParams {
    base: u64,
    length: u64,
    rm_status: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct UvmGetGpuUuidTableParams {
    uuids: [[u8; 16]; 32],
    valid_count: u32,
    rm_status: u32,
}

// Compile-time ABI layout verification against `nvidia-530.41.03` x86_64/aarch64 kernel module.
const _: () = {
    assert!(core::mem::size_of::<NvIoctlCardInfo>() == 72);
    assert!(core::mem::size_of::<NvCardInfoTable>() == 2304);
    assert!(core::mem::size_of::<NvOs21Params>() == 32);
    assert!(core::mem::size_of::<NvOs64Params>() == 40);
    assert!(core::mem::size_of::<NvOs54Params>() == 32);
    assert!(core::mem::size_of::<NvOs00Params>() == 16);
    assert!(core::mem::size_of::<NvOs32Params>() == 184);
    assert!(core::mem::size_of::<NvOs33Params>() == 56);
    assert!(core::mem::size_of::<NvOs34Params>() == 32);
    assert!(core::mem::size_of::<NvOs56Params>() == 40);
};

fn selected_gpu_index(valid_cards: &[NvIoctlCardInfo]) -> Result<usize, SysError> {
    if valid_cards.is_empty() {
        return Err(SysError::new(19, "no active NVIDIA dGPU reported by NV_ESC_CARD_INFO"));
    }
    if let Ok(val) = std::env::var("UNCUDA_GPU_INDEX")
        && let Ok(idx) = val.trim().parse::<usize>()
    {
        if idx < valid_cards.len() {
            return Ok(idx);
        }
        return Err(SysError::new(22, "UNCUDA_GPU_INDEX exceeds available dGPU count"));
    }
    if let Ok(cvd) = std::env::var("CUDA_VISIBLE_DEVICES")
        && let Some(first) = cvd.split(',').next()
        && let Ok(idx) = first.trim().parse::<usize>()
        && idx < valid_cards.len()
    {
        return Ok(idx);
    }
    Ok(0)
}

fn dev_nvidia_cpath(minor: u32) -> Vec<u8> {
    let mut s = format!("/dev/nvidia{minor}").into_bytes();
    s.push(0);
    s
}

unsafe fn rm_alloc_root(ctl_fd: i32) -> Result<u32, SysError> {
    let mut p = NvOs21Params {
        h_root: 0,
        h_object_parent: 0,
        h_object_new: 0,
        h_class: NV01_ROOT_CLIENT,
        p_alloc_parms: 0,
        params_size: 0,
        status: 0,
    };
    unsafe {
        sys_ioctl(
            ctl_fd,
            iowr::<NvOs21Params>(NV_IOCTL_MAGIC, NV_ESC_RM_ALLOC),
            (&mut p as *mut NvOs21Params) as usize,
            "NV_ESC_RM_ALLOC(NV01_ROOT_CLIENT)",
        )?;
    }
    if p.status != 0 || p.h_object_new == 0 {
        return Err(SysError::new(
            (p.status & 0x7fff_ffff).max(22) as i32,
            "RM NV01_ROOT_CLIENT alloc returned non-zero status",
        ));
    }
    Ok(p.h_object_new)
}

unsafe fn rm_alloc_obj(
    ctl_fd: i32,
    h_client: u32,
    h_parent: u32,
    h_new: u32,
    h_class: u32,
    parms_ptr: usize,
    ctx: &'static str,
) -> Result<u32, SysError> {
    let mut p = NvOs64Params {
        h_root: h_client,
        h_object_parent: h_parent,
        h_object_new: h_new,
        h_class,
        p_alloc_parms: parms_ptr as u64,
        p_rights_requested: 0,
        flags: 0,
        status: 0,
    };
    unsafe {
        sys_ioctl(
            ctl_fd,
            iowr::<NvOs64Params>(NV_IOCTL_MAGIC, NV_ESC_RM_ALLOC),
            (&mut p as *mut NvOs64Params) as usize,
            ctx,
        )?;
    }
    if p.status != 0 {
        return Err(SysError::new((p.status & 0x7fff_ffff) as i32, ctx));
    }
    Ok(p.h_object_new)
}

unsafe fn rm_ctrl(
    ctl_fd: i32,
    h_client: u32,
    h_object: u32,
    cmd: u32,
    params_ptr: usize,
    params_size: u32,
    ctx: &'static str,
) -> Result<(), SysError> {
    let mut p = NvOs54Params {
        h_client,
        h_object,
        cmd,
        flags: 0,
        params: params_ptr as u64,
        params_size,
        status: 0,
    };
    unsafe {
        sys_ioctl(
            ctl_fd,
            iowr::<NvOs54Params>(NV_IOCTL_MAGIC, NV_ESC_RM_CONTROL),
            (&mut p as *mut NvOs54Params) as usize,
            ctx,
        )?;
    }
    if p.status != 0 {
        return Err(SysError::new((p.status & 0x7fff_ffff) as i32, ctx));
    }
    Ok(())
}

unsafe fn rm_free_obj(ctl_fd: i32, h_client: u32, h_parent: u32, h_old: u32) {
    if ctl_fd < 0 || h_client == 0 || h_old == 0 {
        return;
    }
    let mut p = NvOs00Params {
        h_root: h_client,
        h_object_parent: h_parent,
        h_object_old: h_old,
        status: 0,
    };
    let _ = unsafe {
        sys_ioctl(
            ctl_fd,
            iowr::<NvOs00Params>(NV_IOCTL_MAGIC, NV_ESC_RM_FREE),
            (&mut p as *mut NvOs00Params) as usize,
            "NV_ESC_RM_FREE",
        )
    };
}

fn parse_hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_ascii_gpu_uuid(ascii: &[u8]) -> Option<[u8; 16]> {
    let s = core::str::from_utf8(ascii).ok()?;
    let idx = s.find("GPU-")?;
    let body = &s[idx + 4..];
    let mut out = [0u8; 16];
    let mut n = 0usize;
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && n < 16 {
        if bytes[i] == b'-' {
            i += 1;
            continue;
        }
        if i + 1 >= bytes.len() {
            return None;
        }
        let hi = parse_hex_nibble(bytes[i])?;
        let lo = parse_hex_nibble(bytes[i + 1])?;
        out[n] = (hi << 4) | lo;
        n += 1;
        i += 2;
    }
    if n == 16 { Some(out) } else { None }
}

fn query_subdevice_arch_and_uuid(
    ctl_fd: i32,
    uvm_fd: Option<i32>,
    gpu_idx: usize,
    h_client: u32,
    h_subdev: u32,
    fb_size_bytes: u64,
) -> (GpuCharacteristics, [u8; 16]) {
    // 1. Query MC_GET_ARCH_INFO (`0x20801701`: `[arch, impl, rev]`, e.g., `0x140, 0x0, 0xa1` for GV100)
    let mut arch_words = [0u32; 4];
    let _ = unsafe {
        rm_ctrl(
            ctl_fd,
            h_client,
            h_subdev,
            NV2080_CTRL_CMD_MC_GET_ARCH_INFO,
            arch_words.as_mut_ptr() as usize,
            12,
            "NV2080_CTRL_CMD_MC_GET_ARCH_INFO",
        )
    };
    let arch = if arch_words[0] != 0 { arch_words[0] } else { 0x140 };
    let impl_id = arch_words[1];
    let rev = if arch_words[2] != 0 { arch_words[2] } else { 0xa1 };

    // Derive SM version, compute/gpfifo classes, and chip name from silicon architecture ID
    let (sm_ver, compute_cls, gpfifo_cls, dma_cls, chip_bytes, num_gpc, tpc_per_gpc, l2_bytes): (
        u32,
        u32,
        u32,
        u32,
        [u8; 8],
        u32,
        u32,
        u64,
    ) = match arch {
        0x140 => (
            0x0700,
            CLASS_VOLTA_COMPUTE_A,
            VOLTA_CHANNEL_GPFIFO_A,
            VOLTA_DMA_COPY_A,
            *b"gv100\0\0\0",
            6,
            7, // 6 GPC (80 SMs / 40 active TPCs across 6 GPCs on V100)
            6 * 1024 * 1024,
        ),
        0x150 => (
            0x0702,
            CLASS_VOLTA_COMPUTE_A,
            VOLTA_CHANNEL_GPFIFO_A,
            VOLTA_DMA_COPY_A,
            *b"gv11b\0\0\0",
            1,
            4,
            512 * 1024,
        ),
        _ => (
            0x0700,
            CLASS_VOLTA_COMPUTE_A,
            VOLTA_CHANNEL_GPFIFO_A,
            VOLTA_DMA_COPY_A,
            *b"dgpu\0\0\0\0",
            6,
            7,
            6 * 1024 * 1024,
        ),
    };

    // 2. Query 16-byte GPU UUID via `NV2080_CTRL_CMD_GPU_GET_GID_INFO` (`0x2080014a`) or UVM table
    #[repr(C)]
    struct GidParams {
        index: u32,
        flags: u32,
        length: u32,
        data: [u8; 256],
    }
    let mut uuid = [0u8; 16];
    let mut got_uuid = false;

    // Try exact binary 16-byte UUID (`NV2080_GPU_CMD_GPU_GET_GID_FLAGS_FORMAT_BINARY = 2`, verified on 530.41.03)
    let mut gid = GidParams {
        index: 0,
        flags: 2,
        length: 0,
        data: [0u8; 256],
    };
    if unsafe {
        rm_ctrl(
            ctl_fd,
            h_client,
            h_subdev,
            NV2080_CTRL_CMD_GPU_GET_GID_INFO,
            (&mut gid as *mut GidParams) as usize,
            core::mem::size_of::<GidParams>() as u32,
            "NV2080_CTRL_CMD_GPU_GET_GID_INFO(BINARY_V2)",
        )
    }
    .is_ok()
        && gid.data[..16].iter().any(|&b| b != 0)
    {
        uuid.copy_from_slice(&gid.data[..16]);
        got_uuid = true;
    }

    if !got_uuid {
        gid.flags = 0; // ASCII fallback (`GPU-xxxxxxxx-...`)
        gid.length = 0;
        gid.data.fill(0);
        if unsafe {
            rm_ctrl(
                ctl_fd,
                h_client,
                h_subdev,
                NV2080_CTRL_CMD_GPU_GET_GID_INFO,
                (&mut gid as *mut GidParams) as usize,
                core::mem::size_of::<GidParams>() as u32,
                "NV2080_CTRL_CMD_GPU_GET_GID_INFO(ASCII)",
            )
        }
        .is_ok()
            && let Some(parsed) = parse_ascii_gpu_uuid(&gid.data)
        {
            uuid = parsed;
            got_uuid = true;
        }
    }

    if !got_uuid
        && let Some(ufd) = uvm_fd
    {
        let mut tbl: UvmGetGpuUuidTableParams = unsafe { core::mem::zeroed() };
        if unsafe {
            sys_ioctl(
                ufd,
                UVM_GET_GPU_UUID_TABLE,
                (&mut tbl as *mut UvmGetGpuUuidTableParams) as usize,
                "UVM_GET_GPU_UUID_TABLE",
            )
        }
        .is_ok()
            && tbl.rm_status == 0
            && (gpu_idx as u32) < tbl.valid_count
        {
            uuid = tbl.uuids[gpu_idx];
        }
    }

    // Check short name string if available (for diagnostic validation)
    let mut short_name = [0u8; 64];
    let _ = unsafe {
        rm_ctrl(
            ctl_fd,
            h_client,
            h_subdev,
            NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING,
            short_name.as_mut_ptr() as usize,
            64,
            "NV2080_CTRL_CMD_GPU_GET_SHORT_NAME_STRING",
        )
    };

    // Query true physical HBM2/VRAM size in KiB via `NV2080_CTRL_CMD_FB_GET_INFO_V2` (`0x20801303`, 436B)
    // because `NvIoctlCardInfo.fb_size` reports only the 256 MiB PCIe BAR1 aperture on V100.
    let mut fb_info = [0u32; 109];
    fb_info[0] = 1; // fbInfoListSize = 1
    fb_info[1] = 0x0000_0009; // NV2080_CTRL_FB_INFO_INDEX_RAM_SIZE (KiB)
    let vram_bytes = if unsafe {
        rm_ctrl(
            ctl_fd,
            h_client,
            h_subdev,
            NV2080_CTRL_CMD_FB_GET_INFO_V2,
            fb_info.as_mut_ptr() as usize,
            436,
            "NV2080_CTRL_CMD_FB_GET_INFO_V2",
        )
    }
    .is_ok()
        && fb_info[2] > 0
    {
        (fb_info[2] as u64) * 1024
    } else {
        fb_size_bytes
    };

    let ch = GpuCharacteristics {
        arch,
        impl_id,
        rev,
        num_gpc,
        l2_cache_size: l2_bytes,
        on_board_video_memory_size: vram_bytes,
        num_tpc_per_gpc: tpc_per_gpc,
        bus_type: 1, // PCIe / NVLink dGPU
        big_page_size: 65536,
        compression_page_size: 65536,
        pde_coverage_bit_count: 21,
        available_big_page_sizes: 65536,
        // Coherent PCIe Sysmem + Volta USERD MMIO Doorbell active
        flags: crate::nvgpu::NVGPU_GPU_FLAGS_SUPPORT_TSG
            | crate::nvgpu::NVGPU_GPU_FLAGS_SUPPORT_IO_COHERENCE
            | crate::nvgpu::NVGPU_GPU_FLAGS_SUPPORT_USERMODE_SUBMIT,
        twod_class: 0,
        threed_class: 0,
        compute_class: compute_cls,
        gpfifo_class: gpfifo_cls,
        inline_to_memory_class: 0xa140,
        dma_copy_class: dma_cls,
        gpc_mask: (1u32 << num_gpc) - 1,
        sm_arch_sm_version: sm_ver,
        sm_arch_spa_version: sm_ver,
        sm_arch_warp_count: 64,
        gpu_va_bit_count: 49,
        chipname: chip_bytes,
        ..GpuCharacteristics::default()
    };
    (ch, uuid)
}

/// Probe discrete NVIDIA dGPU characteristics directly via `/dev/nvidiactl` + `/dev/nvidia<N>`
/// without loading `libcuda.so` or allocating compute channels.
pub fn probe_dgpu_characteristics() -> Result<GpuCharacteristics, SysError> {
    let ctl_fd = sys_open(b"/dev/nvidiactl\0", O_RDWR | O_CLOEXEC)?;
    let mut table: NvCardInfoTable = unsafe { core::mem::zeroed() };
    let card_res = unsafe {
        sys_ioctl(
            ctl_fd,
            iowr::<NvCardInfoTable>(NV_IOCTL_MAGIC, NV_ESC_CARD_INFO),
            (&mut table as *mut NvCardInfoTable) as usize,
            "NV_ESC_CARD_INFO",
        )
    };
    if let Err(e) = card_res {
        let _ = sys_close(ctl_fd);
        return Err(e);
    }

    let valid: Vec<NvIoctlCardInfo> = table.cards.iter().copied().filter(|c| c.valid != 0).collect();
    let idx = match selected_gpu_index(&valid) {
        Ok(i) => i,
        Err(e) => {
            let _ = sys_close(ctl_fd);
            return Err(e);
        }
    };
    let card = valid[idx];

    let h_client = match unsafe { rm_alloc_root(ctl_fd) } {
        Ok(h) => h,
        Err(e) => {
            let _ = sys_close(ctl_fd);
            return Err(e);
        }
    };

    let mut attach = [0xffff_ffffu32; 64];
    attach[0] = card.gpu_id;
    let _ = unsafe {
        rm_ctrl(
            ctl_fd,
            h_client,
            h_client,
            NV0000_CTRL_CMD_GPU_ATTACH_IDS,
            attach.as_mut_ptr() as usize,
            256,
            "NV0000_CTRL_CMD_GPU_ATTACH_IDS",
        )
    };

    let mut id_info = [0u32; 10];
    id_info[0] = card.gpu_id;
    let dev_inst = if unsafe {
        rm_ctrl(
            ctl_fd,
            h_client,
            h_client,
            NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2,
            id_info.as_mut_ptr() as usize,
            40,
            "NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2",
        )
    }
    .is_ok()
    {
        id_info[2]
    } else {
        idx as u32
    };

    let dev_cpath = dev_nvidia_cpath(card.minor_number);
    let dev_fd = match sys_open(&dev_cpath, O_RDWR | O_CLOEXEC) {
        Ok(fd) => fd,
        Err(e) => {
            unsafe { rm_free_obj(ctl_fd, h_client, h_client, h_client) };
            let _ = sys_close(ctl_fd);
            return Err(e);
        }
    };
    let mut reg_ctl = ctl_fd;
    let _ = unsafe {
        sys_ioctl(
            dev_fd,
            iowr::<i32>(NV_IOCTL_MAGIC, NV_ESC_REGISTER_FD),
            (&mut reg_ctl as *mut i32) as usize,
            "NV_ESC_REGISTER_FD",
        )
    };

    let mut dev_parms = [0u32; 16];
    dev_parms[0] = dev_inst;
    dev_parms[1] = h_client;
    dev_parms[12] = 2; // NV_DEVICE_ALLOCATION_VAMODE_MULTIPLE_VASPACES
    let h_device = 0x5c00_0001u32;
    if let Err(e) = unsafe {
        rm_alloc_obj(
            ctl_fd,
            h_client,
            h_client,
            h_device,
            NV01_DEVICE_0,
            dev_parms.as_mut_ptr() as usize,
            "NV_ESC_RM_ALLOC(NV01_DEVICE_0)",
        )
    } {
        let _ = sys_close(dev_fd);
        unsafe { rm_free_obj(ctl_fd, h_client, h_client, h_client) };
        let _ = sys_close(ctl_fd);
        return Err(e);
    }

    let mut sub_parms = [0u32; 1];
    let h_subdev = 0x5c00_0002u32;
    if let Err(e) = unsafe {
        rm_alloc_obj(
            ctl_fd,
            h_client,
            h_device,
            h_subdev,
            NV20_SUBDEVICE_0,
            sub_parms.as_mut_ptr() as usize,
            "NV_ESC_RM_ALLOC(NV20_SUBDEVICE_0)",
        )
    } {
        unsafe {
            rm_free_obj(ctl_fd, h_client, h_client, h_device);
            rm_free_obj(ctl_fd, h_client, h_client, h_client);
        }
        let _ = sys_close(dev_fd);
        let _ = sys_close(ctl_fd);
        return Err(e);
    }

    let (ch, _uuid) = query_subdevice_arch_and_uuid(ctl_fd, None, idx, h_client, h_subdev, card.fb_size);

    unsafe {
        rm_free_obj(ctl_fd, h_client, h_device, h_subdev);
        rm_free_obj(ctl_fd, h_client, h_client, h_device);
        rm_free_obj(ctl_fd, h_client, h_client, h_client);
    }
    let _ = sys_close(dev_fd);
    let _ = sys_close(ctl_fd);
    Ok(ch)
}

/// Owned RM + UVM memory allocation backed either by 900 GB/s HBM2 `VIDMEM` (CPU-mapped via BAR1)
/// or PCIe-coherent `SYSMEM`, mapped at identical 64-bit CPU & GPU virtual addresses (`cpu_ptr == gpu_va`).
pub struct DgpuUnifiedAllocation {
    pub ctl_fd: i32,
    pub uvm_fd: i32,
    pub h_client: u32,
    pub h_device: u32,
    pub h_map_owner: u32,
    pub h_memory: u32,
    pub linear_addr: u64,
    pub uvm_mapped: bool,
    pub cpu_ptr: *mut u8,
    pub gpu_va: u64,
    pub alloc_size: usize,
    pub is_vidmem: bool,
    pub bar1_counter: Option<Arc<AtomicUsize>>,
}

impl DgpuUnifiedAllocation {
    pub fn teardown(&mut self) {
        if self.alloc_size == 0 {
            return;
        }
        let sz = self.alloc_size;
        self.alloc_size = 0;
        DGPU_LIVE_BYTES.fetch_sub(sz, Ordering::Relaxed);
        if self.is_vidmem
            && let Some(ref bar1) = self.bar1_counter
        {
            bar1.fetch_sub(sz, Ordering::Relaxed);
        }

        if self.uvm_mapped && self.uvm_fd >= 0 && self.gpu_va != 0 {
            let mut uf = UvmFreeParams {
                base: self.gpu_va,
                length: sz as u64,
                rm_status: 0,
                _pad: 0,
            };
            let _ = unsafe {
                sys_ioctl(
                    self.uvm_fd,
                    UVM_FREE,
                    (&mut uf as *mut UvmFreeParams) as usize,
                    "UVM_FREE",
                )
            };
            self.uvm_mapped = false;
        }

        if !self.cpu_ptr.is_null() {
            if self.gpu_va != 0 {
                // Replace mapping back with PROT_NONE reservation inside our UVA arena so the address stays reserved
                let _ = unsafe {
                    sys_mmap_at(
                        self.cpu_ptr as usize,
                        sz,
                        PROT_NONE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                        -1,
                        0,
                    )
                };
            } else {
                let _ = unsafe { sys_munmap(self.cpu_ptr, sz) };
            }
            self.cpu_ptr = core::ptr::null_mut();
        }

        if self.ctl_fd >= 0 && self.h_client != 0 && self.h_memory != 0 {
            if self.linear_addr != 0 {
                let mut unmap = NvOs34Params {
                    h_client: self.h_client,
                    h_device: self.h_map_owner,
                    h_memory: self.h_memory,
                    _pad0: 0,
                    p_linear_address: self.linear_addr,
                    status: 0,
                    flags: if self.is_vidmem { 2 } else { 1 },
                };
                let _ = unsafe {
                    sys_ioctl(
                        self.ctl_fd,
                        iowr::<NvOs34Params>(NV_IOCTL_MAGIC, NV_ESC_RM_UNMAP_MEMORY),
                        (&mut unmap as *mut NvOs34Params) as usize,
                        "NV_ESC_RM_UNMAP_MEMORY",
                    )
                };
                self.linear_addr = 0;
            }
            unsafe { rm_free_obj(self.ctl_fd, self.h_client, self.h_device, self.h_memory) };
            self.h_memory = 0;
        }
    }
}

impl Drop for DgpuUnifiedAllocation {
    fn drop(&mut self) {
        self.teardown();
    }
}

/// Live Zero-CUDA Discrete NVIDIA dGPU Driver State (`RM` + `UVM` + `0xC36F` GPFIFO + `0xC3C0` Volta Compute).
pub struct DgpuRmUvmDriver {
    pub ctl_fd: i32,
    pub dev_fd: i32,
    pub uvm_fd: i32,
    pub minor_number: u32,
    pub h_client: u32,
    pub h_device: u32,
    pub h_subdev: u32,
    pub h_usermode: u32,
    pub h_vaspace: u32,
    pub h_tsg: u32,
    pub h_ctxshare: u32,
    pub h_channel: u32,
    pub h_compute: u32,
    pub gpu_uuid: [u8; 16],
    pub props: GpuCharacteristics,
    next_rm_handle: AtomicU32,
    uva_reserved_base: *mut u8,
    smem_win_reserved: *mut u8,
    lmem_win_reserved: *mut u8,
    bar1_live_bytes: Arc<AtomicUsize>,
    usermode_bar0_ptr: *mut u8,
    usermode_linear_addr: u64,
    gpfifo_alloc: Option<DgpuUnifiedAllocation>,
    userd_alloc: Option<DgpuUnifiedAllocation>,
    chan_uvm_base: u64,
    chan_uvm_len: u64,
    gp_put: AtomicU32,
    work_submit_token: u32,
}

unsafe impl Send for DgpuRmUvmDriver {}
unsafe impl Sync for DgpuRmUvmDriver {}

impl DgpuRmUvmDriver {
    const GPFIFO_ENTRIES: u32 = 1024;
    /// Safe BAR1 budget (`192 MiB` out of `256 MiB` V100 BAR1 aperture; spills seamlessly to coherent Sysmem).
    const MAX_BAR1_VIDMEM_BYTES: usize = 192 * 1024 * 1024;

    pub fn open_and_init_channel(
        va_alloc_2mb: &mut dyn FnMut(u64) -> Result<u64, SysError>,
    ) -> Result<Self, SysError> {
        let ctl_fd = sys_open(b"/dev/nvidiactl\0", O_RDWR | O_CLOEXEC)?;
        let sys_p = NvIoctlSysParams {
            memblock_size: 0x2000_0000,
        };
        let _ = unsafe {
            sys_ioctl(
                ctl_fd,
                iowr::<NvIoctlSysParams>(NV_IOCTL_MAGIC, NV_ESC_SYS_PARAMS),
                (&sys_p as *const NvIoctlSysParams) as usize,
                "NV_ESC_SYS_PARAMS",
            )
        };

        let mut table: NvCardInfoTable = unsafe { core::mem::zeroed() };
        unsafe {
            sys_ioctl(
                ctl_fd,
                iowr::<NvCardInfoTable>(NV_IOCTL_MAGIC, NV_ESC_CARD_INFO),
                (&mut table as *mut NvCardInfoTable) as usize,
                "NV_ESC_CARD_INFO",
            )?;
        }
        let valid: Vec<NvIoctlCardInfo> =
            table.cards.iter().copied().filter(|c| c.valid != 0).collect();
        let gpu_idx = selected_gpu_index(&valid)?;
        let card = valid[gpu_idx];

        let h_client = unsafe { rm_alloc_root(ctl_fd)? };

        // Open & initialize `/dev/nvidia-uvm`
        let uvm_fd = sys_open(b"/dev/nvidia-uvm\0", O_RDWR | O_CLOEXEC)?;
        let mut uvm_init = UvmInitializeParams {
            flags: 0,
            rm_status: 0,
            _pad: 0,
        };
        unsafe {
            sys_ioctl(
                uvm_fd,
                UVM_INITIALIZE,
                (&mut uvm_init as *mut UvmInitializeParams) as usize,
                "UVM_INITIALIZE",
            )?;
        }
        if uvm_init.rm_status != 0 {
            return Err(SysError::new(22, "UVM_INITIALIZE returned non-zero rmStatus"));
        }

        // Reserve 2 GiB contiguous 2MiB-aligned UVA window at `0x02_0000_0000` (`PROT_NONE`)
        let uva_reserved_base = unsafe {
            sys_mmap_at(
                VOLTA_UVA_ARENA_BASE as usize,
                VOLTA_UVA_ARENA_SIZE as usize,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )?
        };
        if (uva_reserved_base as u64) != VOLTA_UVA_ARENA_BASE {
            let _ = unsafe { sys_munmap(uva_reserved_base, VOLTA_UVA_ARENA_SIZE as usize) };
            return Err(SysError::new(
                12,
                "failed reserving fixed 40-bit Volta UVA aperture at 0x02_0000_0000",
            ));
        }

        // Also reserve 16 MiB `PROT_NONE` guard windows for shared & local memory windows
        let smem_win_reserved = unsafe {
            sys_mmap_at(
                VOLTA_SHARED_MEM_WINDOW_BASE as usize,
                16 * 1024 * 1024,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        }
        .unwrap_or(core::ptr::null_mut());
        let lmem_win_reserved = unsafe {
            sys_mmap_at(
                VOLTA_LOCAL_MEM_WINDOW_BASE as usize,
                16 * 1024 * 1024,
                PROT_NONE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        }
        .unwrap_or(core::ptr::null_mut());

        // Attach selected GPU & open `/dev/nvidia<minor>`
        let mut attach = [0xffff_ffffu32; 64];
        attach[0] = card.gpu_id;
        unsafe {
            rm_ctrl(
                ctl_fd,
                h_client,
                h_client,
                NV0000_CTRL_CMD_GPU_ATTACH_IDS,
                attach.as_mut_ptr() as usize,
                256,
                "NV0000_CTRL_CMD_GPU_ATTACH_IDS",
            )?;
        }

        let mut id_info = [0u32; 10];
        id_info[0] = card.gpu_id;
        let dev_inst = if unsafe {
            rm_ctrl(
                ctl_fd,
                h_client,
                h_client,
                NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2,
                id_info.as_mut_ptr() as usize,
                40,
                "NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2",
            )
        }
        .is_ok()
        {
            id_info[2]
        } else {
            gpu_idx as u32
        };

        let dev_cpath = dev_nvidia_cpath(card.minor_number);
        let dev_fd = sys_open(&dev_cpath, O_RDWR | O_CLOEXEC)?;
        let mut reg_ctl = ctl_fd;
        let _ = unsafe {
            sys_ioctl(
                dev_fd,
                iowr::<i32>(NV_IOCTL_MAGIC, NV_ESC_REGISTER_FD),
                (&mut reg_ctl as *mut i32) as usize,
                "NV_ESC_REGISTER_FD",
            )
        };

        // Allocate `NV01_DEVICE_0` (`0x80`, `vaMode = MULTIPLE_VASPACES = 2`) & `NV20_SUBDEVICE_0` (`0x2080`)
        let mut dev_parms = [0u32; 16];
        dev_parms[0] = dev_inst;
        dev_parms[1] = h_client;
        dev_parms[12] = 2;
        let h_device = unsafe {
            rm_alloc_obj(
                ctl_fd,
                h_client,
                h_client,
                0x5c00_0010,
                NV01_DEVICE_0,
                dev_parms.as_mut_ptr() as usize,
                "NV_ESC_RM_ALLOC(NV01_DEVICE_0)",
            )?
        };

        let mut sub_parms = [0u32; 1];
        let h_subdev = unsafe {
            rm_alloc_obj(
                ctl_fd,
                h_client,
                h_device,
                0x5c00_0011,
                NV20_SUBDEVICE_0,
                sub_parms.as_mut_ptr() as usize,
                "NV_ESC_RM_ALLOC(NV20_SUBDEVICE_0)",
            )?
        };

        let (props, gpu_uuid) = query_subdevice_arch_and_uuid(
            ctl_fd,
            Some(uvm_fd),
            gpu_idx,
            h_client,
            h_subdev,
            card.fb_size,
        );

        // Allocate `VOLTA_USERMODE_A` (`0xC361`) and map 64 KiB BAR0 MMIO Doorbell page
        let h_usermode = unsafe {
            rm_alloc_obj(
                ctl_fd,
                h_client,
                h_subdev,
                0x5c00_0012,
                VOLTA_USERMODE_A,
                0,
                "NV_ESC_RM_ALLOC(VOLTA_USERMODE_A)",
            )?
        };
        let mut exp_um = [h_usermode, 0x0008_0002, 0x0000_0003];
        let _ = unsafe {
            rm_ctrl(
                ctl_fd,
                h_client,
                h_client,
                NV0000_CTRL_CMD_OS_UNIX_EXPORT_OBJECT_TO_FD,
                exp_um.as_mut_ptr() as usize,
                12,
                "EXPORT_OBJECT_TO_FD(USERMODE)",
            )
        };
        let um_fd = sys_open(&dev_cpath, O_RDWR | O_CLOEXEC)?;
        let mut map_um = NvOs33Params {
            h_client,
            h_device: h_subdev,
            h_memory: h_usermode,
            _pad0: 0,
            offset: 0,
            length: 0x10000,
            p_linear_address: 0,
            status: 0,
            flags: 0x0308_0002,
            fd: um_fd,
            _pad1: 0,
        };
        let um_res = unsafe {
            sys_ioctl(
                ctl_fd,
                iowr::<NvOs33Params>(NV_IOCTL_MAGIC, NV_ESC_RM_MAP_MEMORY),
                (&mut map_um as *mut NvOs33Params) as usize,
                "NV_ESC_RM_MAP_MEMORY(VOLTA_USERMODE_A)",
            )
        };
        if um_res.is_err() || map_um.status != 0 {
            let _ = sys_close(um_fd);
            return Err(SysError::new(22, "NV_ESC_RM_MAP_MEMORY(VOLTA_USERMODE_A) failed"));
        }
        let usermode_bar0_ptr =
            unsafe { sys_mmap(0x10000, PROT_WRITE, MAP_SHARED, um_fd, 0) }?;
        let _ = sys_close(um_fd);

        // Allocate 49-bit `FERMI_VASPACE_A` (`0x90F1`) & bind GPU + VASpace to `/dev/nvidia-uvm`
        #[repr(C)]
        struct VaSpaceAllocParams {
            index: u32,
            flags: u32,
            va_size: u64,
            va_start_internal: u64,
            va_limit_internal: u64,
            big_page_size: u32,
            _pad: u32,
            va_base: u64,
        }
        let mut vas_parms = VaSpaceAllocParams {
            index: 0,
            flags: 0x48,
            va_size: 0x0002_0000_0000_0000, // 49-bit Volta GMMU VA (512 TiB)
            va_start_internal: 0,
            va_limit_internal: 0,
            big_page_size: 0,
            _pad: 0,
            va_base: 0x1000,
        };
        let h_vaspace = unsafe {
            rm_alloc_obj(
                ctl_fd,
                h_client,
                h_device,
                0x5c00_0013,
                FERMI_VASPACE_A,
                (&mut vas_parms as *mut VaSpaceAllocParams) as usize,
                "NV_ESC_RM_ALLOC(FERMI_VASPACE_A)",
            )?
        };

        let mut reg_gpu = UvmRegisterGpuParams {
            gpu_uuid,
            numa_enabled: 0,
            _pad0: [0; 3],
            numa_node_id: -1,
            rm_ctrl_fd: ctl_fd,
            h_client,
            h_smc_part_ref: 0,
            rm_status: 0,
        };
        unsafe {
            sys_ioctl(
                uvm_fd,
                UVM_REGISTER_GPU,
                (&mut reg_gpu as *mut UvmRegisterGpuParams) as usize,
                "UVM_REGISTER_GPU",
            )?;
        }
        if reg_gpu.rm_status != 0 {
            return Err(SysError::new(22, "UVM_REGISTER_GPU returned non-zero rmStatus"));
        }

        let mut rg = UvmCreateRangeGroupParams::default();
        let _ = unsafe {
            sys_ioctl(
                uvm_fd,
                UVM_CREATE_RANGE_GROUP,
                (&mut rg as *mut UvmCreateRangeGroupParams) as usize,
                "UVM_CREATE_RANGE_GROUP",
            )
        };

        let mut reg_vas = UvmRegisterGpuVaspaceParams {
            gpu_uuid,
            rm_ctrl_fd: ctl_fd,
            h_client,
            h_vaspace,
            rm_status: 0,
        };
        unsafe {
            sys_ioctl(
                uvm_fd,
                UVM_REGISTER_GPU_VASPACE,
                (&mut reg_vas as *mut UvmRegisterGpuVaspaceParams) as usize,
                "UVM_REGISTER_GPU_VASPACE",
            )?;
        }
        if reg_vas.rm_status != 0 {
            return Err(SysError::new(22, "UVM_REGISTER_GPU_VASPACE returned non-zero rmStatus"));
        }

        // Allocate `KEPLER_CHANNEL_GROUP_A (0xA06C)` (`engineType = 1` = GR/Compute)
        // and `FERMI_CONTEXT_SHARE_A (0x9067)`
        let mut tsg_parms = [0u32, 0, 0, 1];
        let h_tsg = unsafe {
            rm_alloc_obj(
                ctl_fd,
                h_client,
                h_device,
                0x5c00_0014,
                KEPLER_CHANNEL_GROUP_A,
                tsg_parms.as_mut_ptr() as usize,
                "NV_ESC_RM_ALLOC(KEPLER_CHANNEL_GROUP_A)",
            )?
        };

        let mut ctxs_parms = [h_vaspace, 1u32, 0x3fu32, 0u32];
        let h_ctxshare = unsafe {
            rm_alloc_obj(
                ctl_fd,
                h_client,
                h_tsg,
                0x5c00_0015,
                FERMI_CONTEXT_SHARE_A,
                ctxs_parms.as_mut_ptr() as usize,
                "NV_ESC_RM_ALLOC(FERMI_CONTEXT_SHARE_A)",
            )?
        };

        let mut drv = Self {
            ctl_fd,
            dev_fd,
            uvm_fd,
            minor_number: card.minor_number,
            h_client,
            h_device,
            h_subdev,
            h_usermode,
            h_vaspace,
            h_tsg,
            h_ctxshare,
            h_channel: 0,
            h_compute: 0,
            gpu_uuid,
            props,
            next_rm_handle: AtomicU32::new(0x5c00_0100),
            uva_reserved_base,
            smem_win_reserved,
            lmem_win_reserved,
            bar1_live_bytes: Arc::new(AtomicUsize::new(0)),
            usermode_bar0_ptr,
            usermode_linear_addr: map_um.p_linear_address,
            gpfifo_alloc: None,
            userd_alloc: None,
            chan_uvm_base: 0,
            chan_uvm_len: 0,
            gp_put: AtomicU32::new(0),
            work_submit_token: 0,
        };

        // Allocate `2 MiB` GPFIFO + `USERD` (`+0x2000`) slab in HBM2 `VIDMEM` (matching `libcuda.so` GV100 layout
        // and avoiding PCIe sysmem `GP_PUT` ordering hazards noted in `uvm_channel.c:1383`!), plus 4 KiB error notifier,
        // and carve a `128 MiB` UVM channel VA window for 80-SM Volta GR ctxsw/preemption/PM resources.
        let gpfifo_va = va_alloc_2mb(0x20_0000)?;
        let gpfifo_alloc = drv.alloc_unified_at(gpfifo_va, 0x20_0000, true, false)?;
        let err_notifier_alloc = drv.alloc_unified_at(0, 0x1000, false, true)?;
        let chan_uvm_len = 0x0800_0000u64; // 128 MiB channel resource VA window
        let chan_uvm_base = va_alloc_2mb(chan_uvm_len)?;

        let mut ch_parms = NvChannelGpfifoAllocParams {
            h_object_error: err_notifier_alloc.h_memory,
            h_object_buffer: gpfifo_alloc.h_memory,
            gp_fifo_offset: gpfifo_alloc.gpu_va,
            gp_fifo_entries: Self::GPFIFO_ENTRIES,
            flags: 0,
            h_context_share: h_ctxshare,
            h_vaspace: 0,
            h_userd_memory: [gpfifo_alloc.h_memory, 0, 0, 0, 0, 0, 0, 0],
            userd_offset: [0x2000, 0, 0, 0, 0, 0, 0, 0],
            engine_type: 1,
            ..NvChannelGpfifoAllocParams::default()
        };
        let h_channel = unsafe {
            rm_alloc_obj(
                ctl_fd,
                h_client,
                h_tsg,
                0x5c00_0016,
                drv.props.gpfifo_class,
                (&mut ch_parms as *mut NvChannelGpfifoAllocParams) as usize,
                "NV_ESC_RM_ALLOC(VOLTA_CHANNEL_GPFIFO_A)",
            )?
        };
        drv.h_channel = h_channel;
        drv.gpfifo_alloc = Some(gpfifo_alloc);
        drv.userd_alloc = Some(err_notifier_alloc);

        // Instantiate `VOLTA_COMPUTE_A (0xC3C0)` on `h_channel`
        let h_compute = unsafe {
            rm_alloc_obj(
                ctl_fd,
                h_client,
                h_channel,
                0x5c00_0017,
                drv.props.compute_class,
                0,
                "NV_ESC_RM_ALLOC(VOLTA_COMPUTE_A)",
            )?
        };
        drv.h_compute = h_compute;

        let mut sched_ch = [h_compute, drv.props.compute_class, drv.props.compute_class, 1u32];
        let _ = unsafe {
            rm_ctrl(
                ctl_fd,
                h_client,
                h_channel,
                NVC36F_CTRL_GPFIFO_SCHEDULE,
                sched_ch.as_mut_ptr() as usize,
                16,
                "NVC36F_CTRL_GPFIFO_SCHEDULE",
            )
        };

        let mut token: u32 = 0;
        unsafe {
            rm_ctrl(
                ctl_fd,
                h_client,
                h_channel,
                NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN,
                (&mut token as *mut u32) as usize,
                4,
                "NVC36F_CTRL_CMD_GPFIFO_GET_WORK_SUBMIT_TOKEN",
            )?;
        }
        drv.work_submit_token = token;

        // Bind channel to `/dev/nvidia-uvm` (`UVM_REGISTER_CHANNEL`) so GMMU page tables engage
        let mut reg_ch = UvmRegisterChannelParams {
            gpu_uuid,
            rm_ctrl_fd: ctl_fd,
            h_client,
            h_channel,
            base: chan_uvm_base,
            length: chan_uvm_len,
            rm_status: 0,
            _pad: 0,
        };
        unsafe {
            sys_ioctl(
                uvm_fd,
                UVM_REGISTER_CHANNEL,
                (&mut reg_ch as *mut UvmRegisterChannelParams) as usize,
                "UVM_REGISTER_CHANNEL",
            )?;
        }
        if reg_ch.rm_status != 0 {
            return Err(SysError::new(
                (reg_ch.rm_status & 0x7fff_ffff) as i32,
                "UVM_REGISTER_CHANNEL returned non-zero rmStatus",
            ));
        }
        drv.chan_uvm_base = chan_uvm_base;
        drv.chan_uvm_len = chan_uvm_len;

        // Enable `KEPLER_CHANNEL_GROUP_A` runlist scheduling (`NVA06C_CTRL_CMD_GPFIFO_SCHEDULE`:
        // `NVA06C_CTRL_GPFIFO_SCHEDULE_PARAMS { bEnable: NvBool, bSkipSubmit: NvBool }` = 2B on 530.x)
        let mut sched_res = Err(SysError::new(58, "NVA06C_CTRL_CMD_GPFIFO_SCHEDULE"));
        for &sz in &[2u32, 4u32, 1u32, 8u32] {
            let mut enable_tsg = [1u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8, 0u8];
            let r = unsafe {
                rm_ctrl(
                    ctl_fd,
                    h_client,
                    h_tsg,
                    NVA06C_CTRL_CMD_GPFIFO_SCHEDULE,
                    enable_tsg.as_mut_ptr() as usize,
                    sz,
                    "NVA06C_CTRL_CMD_GPFIFO_SCHEDULE",
                )
            };
            if r.is_ok() {
                sched_res = Ok(());
                break;
            }
            sched_res = r;
        }
        sched_res?;

        Ok(drv)
    }

    /// Allocate `size_bytes` backed by 900 GB/s HBM2 `VIDMEM` (if `prefer_vidmem` & within BAR1 budget)
    /// or PCIe-coherent `SYSMEM`, mapped at `target_va` in both CPU userspace and Volta 49-bit GPU VA.
    pub fn alloc_unified_at(
        &self,
        target_va: u64,
        size_bytes: usize,
        prefer_vidmem: bool,
        is_userd_notifier: bool,
    ) -> Result<DgpuUnifiedAllocation, SysError> {
        let align = if is_userd_notifier {
            4096usize
        } else {
            0x20_0000usize // 2 MiB UVM/BAR1 page alignment matching CUDA 12.1 GV100 mappings
        };
        let aligned_size = (size_bytes.max(align) + align - 1) & !(align - 1);

        let use_vidmem = prefer_vidmem
            && !is_userd_notifier
            && (self.bar1_live_bytes.load(Ordering::Relaxed) + aligned_size
                <= Self::MAX_BAR1_VIDMEM_BYTES);

        let h_memory = self.next_rm_handle.fetch_add(1, Ordering::Relaxed);
        let mut heap = NvOs32Params { words: [0u32; 46] };
        heap.words[0] = self.h_client; // hRoot
        heap.words[1] = self.h_device; // hObjectParent
        heap.words[2] = 2; // NVOS32_FUNCTION_ALLOC_SIZE

        if use_vidmem {
            heap.words[10] = self.h_client; // owner
            heap.words[11] = h_memory;
            heap.words[12] = 0; // type = IMAGE/DEFAULT
            heap.words[13] = 0x0001_c101; // attr2 (64KB/2MB VIDMEM)
            heap.words[14] = 0x1180_0000; // attr (VIDMEM)
            heap.words[18] = 0x0000_0100; // format
            let sz64 = aligned_size as u64;
            heap.words[22] = sz64 as u32;
            heap.words[23] = (sz64 >> 32) as u32;
            heap.words[24] = 0x0020_0000; // 2 MiB alignment
            heap.words[25] = 0;
            heap.words[36] = 0x0010_0005; // ALIGNMENT_FORCE
        } else {
            heap.words[10] = if is_userd_notifier {
                self.h_device
            } else {
                self.h_client
            };
            heap.words[11] = h_memory;
            heap.words[12] = if is_userd_notifier { 0x0d } else { 0 };
            heap.words[13] = 0x0000_c001; // attr2 (coherent SYSMEM)
            heap.words[14] = 0x2a80_0000; // attr (SYSMEM)
            heap.words[18] = 0x0000_0100;
            let sz64 = aligned_size as u64;
            heap.words[22] = sz64 as u32;
            heap.words[23] = (sz64 >> 32) as u32;
            heap.words[36] = if is_userd_notifier {
                0x0000_0009
            } else {
                0x0000_0005
            };
        }

        let heap_res = unsafe {
            sys_ioctl(
                self.ctl_fd,
                iowr::<NvOs32Params>(NV_IOCTL_MAGIC, NV_ESC_RM_VID_HEAP_CONTROL),
                (&mut heap as *mut NvOs32Params) as usize,
                "NV_ESC_RM_VID_HEAP_CONTROL",
            )
        };
        if let Err(e) = heap_res {
            if use_vidmem {
                return self.alloc_unified_at(target_va, size_bytes, false, is_userd_notifier);
            }
            return Err(e);
        }
        let actual_h_mem = if heap.words[11] != 0 {
            heap.words[11]
        } else {
            h_memory
        };

        let mut exp = [
            actual_h_mem,
            0x000c_0000,
            if use_vidmem { 2u32 } else { 1u32 },
        ];
        let _ = unsafe {
            rm_ctrl(
                self.ctl_fd,
                self.h_client,
                self.h_client,
                NV0000_CTRL_CMD_OS_UNIX_EXPORT_OBJECT_TO_FD,
                exp.as_mut_ptr() as usize,
                12,
                "EXPORT_OBJECT_TO_FD(MEM)",
            )
        };

        let map_fd = if use_vidmem {
            let p = dev_nvidia_cpath(self.minor_number);
            sys_open(&p, O_RDWR | O_CLOEXEC)
        } else {
            sys_open(b"/dev/nvidiactl\0", O_RDWR | O_CLOEXEC)
        };
        let map_fd = match map_fd {
            Ok(fd) => fd,
            Err(e) => {
                unsafe { rm_free_obj(self.ctl_fd, self.h_client, self.h_device, actual_h_mem) };
                return Err(e);
            }
        };

        let h_map_owner = if use_vidmem {
            self.h_subdev
        } else {
            self.h_device
        };
        let mut map_p = NvOs33Params {
            h_client: self.h_client,
            h_device: h_map_owner,
            h_memory: actual_h_mem,
            _pad0: 0,
            offset: 0,
            length: aligned_size as u64,
            p_linear_address: 0,
            status: 0,
            flags: if use_vidmem { 0x010d_0000 } else { 0x030c_8000 },
            fd: map_fd,
            _pad1: 0,
        };
        let map_res = unsafe {
            sys_ioctl(
                self.ctl_fd,
                iowr::<NvOs33Params>(NV_IOCTL_MAGIC, NV_ESC_RM_MAP_MEMORY),
                (&mut map_p as *mut NvOs33Params) as usize,
                "NV_ESC_RM_MAP_MEMORY",
            )
        };
        if map_res.is_err() || map_p.status != 0 {
            let _ = sys_close(map_fd);
            unsafe { rm_free_obj(self.ctl_fd, self.h_client, self.h_device, actual_h_mem) };
            if use_vidmem {
                return self.alloc_unified_at(target_va, size_bytes, false, is_userd_notifier);
            }
            return Err(SysError::new(22, "NV_ESC_RM_MAP_MEMORY failed"));
        }

        let cpu_ptr = match unsafe {
            if is_userd_notifier || target_va == 0 {
                sys_mmap(aligned_size, PROT_READ | PROT_WRITE, MAP_SHARED, map_fd, 0)
            } else {
                sys_mmap_at(
                    target_va as usize,
                    aligned_size,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_FIXED,
                    map_fd,
                    0,
                )
            }
        } {
            Ok(ptr) => ptr,
            Err(e) => {
                let _ = sys_close(map_fd);
                unsafe { rm_free_obj(self.ctl_fd, self.h_client, self.h_device, actual_h_mem) };
                return Err(e);
            }
        };
        let _ = sys_close(map_fd);

        if use_vidmem {
            let mut upd = NvOs56Params {
                h_client: self.h_client,
                h_device: self.h_subdev,
                h_memory: actual_h_mem,
                _pad0: 0,
                p_old_cpu_address: map_p.p_linear_address,
                p_new_cpu_address: cpu_ptr as u64,
                status: 0,
                _pad1: 0,
            };
            let _ = unsafe {
                sys_ioctl(
                    self.ctl_fd,
                    iowr::<NvOs56Params>(NV_IOCTL_MAGIC, NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO),
                    (&mut upd as *mut NvOs56Params) as usize,
                    "NV_ESC_RM_UPDATE_DEVICE_MAPPING_INFO",
                )
            };
        }

        unsafe {
            core::ptr::write_bytes(cpu_ptr, 0, aligned_size);
        }
        memory_barrier_sy();

        // Map into Volta 49-bit GPU VA at `target_va` (skip for host-only `USERD` 4K notifier)
        let mut uvm_mapped = false;
        if !is_userd_notifier {
            let mut ext_range = UvmCreateExternalRangeParams {
                base: target_va,
                length: aligned_size as u64,
                rm_status: 0,
                _pad: 0,
            };
            if let Err(e) = unsafe {
                sys_ioctl(
                    self.uvm_fd,
                    UVM_CREATE_EXTERNAL_RANGE,
                    (&mut ext_range as *mut UvmCreateExternalRangeParams) as usize,
                    "UVM_CREATE_EXTERNAL_RANGE",
                )
            } {
                let mut alloc = DgpuUnifiedAllocation {
                    ctl_fd: self.ctl_fd,
                    uvm_fd: self.uvm_fd,
                    h_client: self.h_client,
                    h_device: self.h_device,
                    h_map_owner,
                    h_memory: actual_h_mem,
                    linear_addr: map_p.p_linear_address,
                    uvm_mapped: false,
                    cpu_ptr,
                    gpu_va: target_va,
                    alloc_size: aligned_size,
                    is_vidmem: use_vidmem,
                    bar1_counter: None,
                };
                DGPU_LIVE_BYTES.fetch_add(aligned_size, Ordering::Relaxed);
                alloc.teardown();
                return Err(e);
            }

            let mut map_ext: UvmMapExternalAllocationParams = unsafe { core::mem::zeroed() };
            map_ext.base = target_va;
            map_ext.length = aligned_size as u64;
            map_ext.offset = 0;
            map_ext.per_gpu_attrs[0] = UvmGpuMappingAttributes {
                gpu_uuid: self.gpu_uuid,
                gpu_mapping_type: 1, // UvmGpuMappingTypeReadWriteAtomic
                gpu_caching_type: 0, // UvmGpuCachingTypeDefault (L2 cached for VIDMEM, coherent for SYSMEM)
                gpu_format_type: 0,
                gpu_element_bits: 0,
                gpu_compression_type: 0,
            };
            map_ext.gpu_attrs_count = 1;
            map_ext.rm_ctrl_fd = self.ctl_fd;
            map_ext.h_client = self.h_client;
            map_ext.h_memory = actual_h_mem;

            let uvm_res = unsafe {
                sys_ioctl(
                    self.uvm_fd,
                    UVM_MAP_EXTERNAL_ALLOCATION,
                    (&mut map_ext as *mut UvmMapExternalAllocationParams) as usize,
                    "UVM_MAP_EXTERNAL_ALLOCATION",
                )
            };
            if uvm_res.is_err() || map_ext.rm_status != 0 {
                let mut alloc = DgpuUnifiedAllocation {
                    ctl_fd: self.ctl_fd,
                    uvm_fd: self.uvm_fd,
                    h_client: self.h_client,
                    h_device: self.h_device,
                    h_map_owner,
                    h_memory: actual_h_mem,
                    linear_addr: map_p.p_linear_address,
                    uvm_mapped: true,
                    cpu_ptr,
                    gpu_va: target_va,
                    alloc_size: aligned_size,
                    is_vidmem: use_vidmem,
                    bar1_counter: None,
                };
                DGPU_LIVE_BYTES.fetch_add(aligned_size, Ordering::Relaxed);
                alloc.teardown();
                return Err(SysError::new(
                    (map_ext.rm_status & 0x7fff_ffff).max(22) as i32,
                    "UVM_MAP_EXTERNAL_ALLOCATION failed",
                ));
            }
            uvm_mapped = true;
        }

        let bar1_counter = if use_vidmem {
            self.bar1_live_bytes.fetch_add(aligned_size, Ordering::Relaxed);
            Some(Arc::clone(&self.bar1_live_bytes))
        } else {
            None
        };
        let new_live = DGPU_LIVE_BYTES.fetch_add(aligned_size, Ordering::Relaxed) + aligned_size;
        DGPU_PEAK_BYTES.fetch_max(new_live, Ordering::Relaxed);

        Ok(DgpuUnifiedAllocation {
            ctl_fd: self.ctl_fd,
            uvm_fd: self.uvm_fd,
            h_client: self.h_client,
            h_device: self.h_device,
            h_map_owner,
            h_memory: actual_h_mem,
            linear_addr: map_p.p_linear_address,
            uvm_mapped,
            cpu_ptr,
            gpu_va: target_va,
            alloc_size: aligned_size,
            is_vidmem: use_vidmem,
            bar1_counter,
        })
    }

    /// Submit a Pushbuffer via **0-syscall Volta `USERD` `GPPut` + BAR0 MMIO `work_submit_token` Doorbell**,
    /// clearing `*sem_cpu_ptr = 0` beforehand and waiting for `expected_seq` (or any non-zero report if `None`).
    pub fn submit_pushbuffer_doorbell(
        &self,
        pb_gpu_va: u64,
        word_len: u32,
        sem_cpu_ptr: *mut u32,
        expected_seq: Option<u32>,
        bar1_flush_ptr: *const u32,
        timeout_ms: u64,
    ) -> Result<u64, SysError> {
        let gpfifo = self
            .gpfifo_alloc
            .as_ref()
            .ok_or_else(|| SysError::new(22, "GPFIFO ring uninitialized"))?;
        // `USERD` (`VoltaAControlGPFifo`) lives at `+0x2000` inside `gpfifo_alloc` (`VIDMEM` via BAR1)
        let userd_base_ptr = unsafe { gpfifo.cpu_ptr.add(0x2000) };

        // Reset completion report word before kicking off GPU so repeated runs of static pushbuffers synchronize cleanly
        unsafe {
            core::ptr::write_volatile(sem_cpu_ptr, 0);
        }

        // Drain any in-flight CPU BAR1 write-combining buffers into HBM2 (`uvm_volta_host.c:33`)
        if !bar1_flush_ptr.is_null() {
            let _ = unsafe { core::ptr::read_volatile(bar1_flush_ptr) };
        }
        memory_barrier_sy();

        let cur_put = self.gp_put.load(Ordering::Relaxed);
        let slot_off = ((cur_put % Self::GPFIFO_ENTRIES) as usize) * core::mem::size_of::<GpFifoEntry>();
        let entry = GpFifoEntry::new(pb_gpu_va, word_len);
        unsafe {
            core::ptr::write_volatile(gpfifo.cpu_ptr.add(slot_off) as *mut GpFifoEntry, entry);
            // Read back GPFIFO entry across BAR1 to guarantee visibility in VIDMEM before advancing GPPut
            let _ = core::ptr::read_volatile(gpfifo.cpu_ptr.add(slot_off) as *const u32);
        }
        memory_barrier_sy();

        let next_put = (cur_put + 1) % Self::GPFIFO_ENTRIES;
        self.gp_put.store(next_put, Ordering::Relaxed);

        let t0 = monotonic_ns();
        unsafe {
            // 1. Update `USERD.GPPut` (`+0x208c` in `gpfifo_alloc` BAR1) & read back to drain BAR1 WC buffer
            let gp_put_ptr = userd_base_ptr.add(USERD_GP_PUT_OFFSET) as *mut u32;
            core::ptr::write_volatile(gp_put_ptr, next_put);
            let _ = core::ptr::read_volatile(gp_put_ptr as *const u32);
            memory_barrier_sy();
            // 2. Ring Volta BAR0 MMIO `NVC361_NOTIFY_CHANNEL_PENDING` (`+0x90`) with `work_submit_token`
            core::ptr::write_volatile(
                self.usermode_bar0_ptr
                    .add(USERMODE_NOTIFY_CHANNEL_PENDING_OFFSET) as *mut u32,
                self.work_submit_token,
            );
        }

        let deadline_ns = t0.saturating_add(timeout_ms.saturating_mul(1_000_000));
        let mut spins = 0u32;
        loop {
            let cur = unsafe { core::ptr::read_volatile(sem_cpu_ptr as *const u32) };
            let done = match expected_seq {
                Some(exp) => cur == exp,
                None => cur != 0,
            };
            if done {
                let elapsed = monotonic_ns().saturating_sub(t0);
                return Ok(elapsed);
            }
            if monotonic_ns() >= deadline_ns {
                return Err(SysError::new(
                    110,
                    "Volta USERD doorbell GPU completion semaphore timed out",
                ));
            }
            if spins < 20_000 {
                core::hint::spin_loop();
                spins += 1;
            } else {
                sys_nanosleep_us(25);
            }
        }
    }
}

impl Drop for DgpuRmUvmDriver {
    fn drop(&mut self) {
        if self.uvm_fd >= 0 && self.h_channel != 0 {
            let mut uch = UvmUnregisterChannelParams {
                gpu_uuid: self.gpu_uuid,
                h_client: self.h_client,
                h_channel: self.h_channel,
                rm_status: 0,
            };
            let _ = unsafe {
                sys_ioctl(
                    self.uvm_fd,
                    UVM_UNREGISTER_CHANNEL,
                    (&mut uch as *mut UvmUnregisterChannelParams) as usize,
                    "UVM_UNREGISTER_CHANNEL",
                )
            };
        }

        if self.ctl_fd >= 0 && self.h_client != 0 {
            if self.h_compute != 0 {
                unsafe { rm_free_obj(self.ctl_fd, self.h_client, self.h_channel, self.h_compute) };
            }
            if self.h_channel != 0 {
                unsafe { rm_free_obj(self.ctl_fd, self.h_client, self.h_tsg, self.h_channel) };
            }
            if self.h_ctxshare != 0 {
                unsafe { rm_free_obj(self.ctl_fd, self.h_client, self.h_tsg, self.h_ctxshare) };
            }
            if self.h_tsg != 0 {
                unsafe { rm_free_obj(self.ctl_fd, self.h_client, self.h_device, self.h_tsg) };
            }
        }

        if let Some(mut g) = self.gpfifo_alloc.take() {
            g.teardown();
        }
        if let Some(mut u) = self.userd_alloc.take() {
            u.teardown();
        }

        if self.uvm_fd >= 0 {
            let mut uvas = UvmRegisterGpuVaspaceParams {
                gpu_uuid: self.gpu_uuid,
                rm_ctrl_fd: self.ctl_fd,
                h_client: self.h_client,
                h_vaspace: self.h_vaspace,
                rm_status: 0,
            };
            let _ = unsafe {
                sys_ioctl(
                    self.uvm_fd,
                    UVM_UNREGISTER_GPU_VASPACE,
                    (&mut uvas as *mut UvmRegisterGpuVaspaceParams) as usize,
                    "UVM_UNREGISTER_GPU_VASPACE",
                )
            };
            let mut ugpu = UvmUnregisterGpuParams {
                gpu_uuid: self.gpu_uuid,
                rm_status: 0,
            };
            let _ = unsafe {
                sys_ioctl(
                    self.uvm_fd,
                    UVM_UNREGISTER_GPU,
                    (&mut ugpu as *mut UvmUnregisterGpuParams) as usize,
                    "UVM_UNREGISTER_GPU",
                )
            };
        }

        if !self.usermode_bar0_ptr.is_null() {
            let _ = unsafe { sys_munmap(self.usermode_bar0_ptr, 0x10000) };
            self.usermode_bar0_ptr = core::ptr::null_mut();
        }

        if self.ctl_fd >= 0 && self.h_client != 0 {
            if self.usermode_linear_addr != 0 {
                let mut unmap = NvOs34Params {
                    h_client: self.h_client,
                    h_device: self.h_subdev,
                    h_memory: self.h_usermode,
                    _pad0: 0,
                    p_linear_address: self.usermode_linear_addr,
                    status: 0,
                    flags: 2,
                };
                let _ = unsafe {
                    sys_ioctl(
                        self.ctl_fd,
                        iowr::<NvOs34Params>(NV_IOCTL_MAGIC, NV_ESC_RM_UNMAP_MEMORY),
                        (&mut unmap as *mut NvOs34Params) as usize,
                        "NV_ESC_RM_UNMAP_MEMORY(USERMODE)",
                    )
                };
            }
            unsafe {
                rm_free_obj(self.ctl_fd, self.h_client, self.h_device, self.h_vaspace);
                rm_free_obj(self.ctl_fd, self.h_client, self.h_subdev, self.h_usermode);
                rm_free_obj(self.ctl_fd, self.h_client, self.h_device, self.h_subdev);
                rm_free_obj(self.ctl_fd, self.h_client, self.h_client, self.h_device);
                rm_free_obj(self.ctl_fd, self.h_client, self.h_client, self.h_client);
            }
        }

        if !self.smem_win_reserved.is_null() {
            let _ = unsafe { sys_munmap(self.smem_win_reserved, 16 * 1024 * 1024) };
            self.smem_win_reserved = core::ptr::null_mut();
        }
        if !self.lmem_win_reserved.is_null() {
            let _ = unsafe { sys_munmap(self.lmem_win_reserved, 16 * 1024 * 1024) };
            self.lmem_win_reserved = core::ptr::null_mut();
        }
        if !self.uva_reserved_base.is_null() {
            let _ = unsafe { sys_munmap(self.uva_reserved_base, VOLTA_UVA_ARENA_SIZE as usize) };
            self.uva_reserved_base = core::ptr::null_mut();
        }

        let _ = sys_close(self.uvm_fd);
        let _ = sys_close(self.dev_fd);
        let _ = sys_close(self.ctl_fd);
    }
}
