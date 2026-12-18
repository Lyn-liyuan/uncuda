//! Hardware Queue Meta Data (`QMD`) & Constant Bank (`c[0x0]`) Builder.
//!
//! Encodes bit-accurate 256-byte aligned QMD descriptors and 512-byte `c[0x0]`
//! constant banks directly in Unified Memory — bypassing `libcuda.so` completely:
//! - **QMD v01.07** (`MAXWELL_COMPUTE_B = 0xB1C0` / `PASCAL_COMPUTE_A = 0xC0C0`, e.g. Jetson Nano `GM20B sm_53`, TX2 `sm_62`)
//! - **QMD v02/v03 descriptor layout info** (`VOLTA_COMPUTE_A = 0xC3C0` Xavier `sm_72`, `AMPERE_COMPUTE_B = 0xC7C0` Orin `sm_87`)

use rfdetr_abi::smmu_map::{CBANK0_PARAM_OFFSET_SM53, CBANK0_TOTAL_BYTES};

/// Compute engine class IDs across NVIDIA Tegra generations.
pub const CLASS_MAXWELL_COMPUTE_B: u32 = 0xB1C0;
pub const CLASS_PASCAL_COMPUTE_A: u32 = 0xC0C0;
pub const CLASS_VOLTA_COMPUTE_A: u32 = 0xC3C0;
pub const CLASS_AMPERE_COMPUTE_B: u32 = 0xC7C0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridDim {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl GridDim {
    pub const fn d1(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }
    pub const fn d2(x: u32, y: u32) -> Self {
        Self { x, y, z: 1 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDim {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

impl BlockDim {
    pub const fn d1(x: u32) -> Self {
        Self { x, y: 1, z: 1 }
    }
    pub const fn d2(x: u32, y: u32) -> Self {
        Self { x, y, z: 1 }
    }
}

/// Optional GPU hardware completion semaphore (`RELEASE0`) triggered automatically
/// by the compute engine after all CTAs of the QMD complete and flush L2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QmdReleaseSemaphore {
    pub gpu_va: u64,
    pub payload: u32,
}

/// Complete specification to materialize one QMD + `c[0x0]` launch slot in Unified Memory.
#[derive(Clone, Copy, Debug)]
pub struct QmdLaunchDesc {
    /// 256-byte aligned offset from `PROGRAM_REGION_BASE_VA` (`0x0e_0000_0000`).
    pub program_offset: u32,
    /// Full 64-bit GPU VA of the kernel SASS entry (used on Volta+ QMD v02/v03).
    pub program_gpu_va: u64,
    pub grid: GridDim,
    pub block: BlockDim,
    pub reg_count: u32,
    pub shared_mem_bytes: u32,
    pub barrier_count: u32,
    /// GPU VA of the 512-byte `c[0x0]` buffer for this kernel launch.
    pub cbank0_gpu_va: u64,
    pub cbank0_size: u32,
    /// Optional GPU VA & size of `.nv.constant2` compiler literal pool (`c[0x2]`).
    pub cbank2_gpu_va: Option<(u64, u32)>,
    /// Optional QMD `RELEASE0` hardware completion semaphore.
    pub release0: Option<QmdReleaseSemaphore>,
}

/// Populate the 512-byte NVIDIA Constant Bank `c[0x0]` image for `sm_53`..`sm_72`:
/// - `+0x00..0x08`: ABI version header (`0x0100_0000`, `0x0300_0000`)
/// - `+0x08..0x14`: `blockDim.{x, y, z}` (read by `ntid` / CTA thread math in SASS)
/// - `+0x14..0x20`: `gridDim.{x, y, z}`
/// - `+0x20..0x2c`: local stack base (`0x00ff_fd80`)
/// - `+0x140..`: raw `#[repr(C)]` kernel parameter struct bytes
pub fn build_cbank0_sm53(grid: GridDim, block: BlockDim, param_bytes: &[u8]) -> [u8; CBANK0_TOTAL_BYTES] {
    assert!(
        CBANK0_PARAM_OFFSET_SM53 + param_bytes.len() <= CBANK0_TOTAL_BYTES,
        "kernel #[repr(C)] params exceed 512B c[0x0] slot"
    );
    let mut buf = [0u8; CBANK0_TOTAL_BYTES];

    let mut put_u32 = |off: usize, val: u32| {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    };

    put_u32(0x00, 0x0100_0000);
    put_u32(0x04, 0x0300_0000);
    put_u32(0x08, block.x);
    put_u32(0x0c, block.y);
    put_u32(0x10, block.z);
    put_u32(0x14, grid.x);
    put_u32(0x18, grid.y);
    put_u32(0x1c, grid.z);
    put_u32(0x20, 0x00ff_fd80);
    put_u32(0x24, 0x0000_2000);
    put_u32(0x28, 0x0000_0001);

    buf[CBANK0_PARAM_OFFSET_SM53..CBANK0_PARAM_OFFSET_SM53 + param_bytes.len()]
        .copy_from_slice(param_bytes);
    buf
}

/// Encode a 256-byte aligned **QMD v01.07** (`[u32; 64]`, active first 48 words = 192B)
/// verified directly against live Tegra X1 `GM20B (0xB1C0)` silicon.
pub fn encode_qmd_v01_07(desc: &QmdLaunchDesc) -> [u32; 64] {
    assert_eq!(
        desc.program_offset & 0x3f,
        0,
        "QMD program_offset must be at least 64-byte aligned"
    );
    assert!(desc.grid.x >= 1 && desc.grid.y >= 1 && desc.grid.z >= 1);
    assert!(desc.block.x >= 1 && desc.block.y >= 1 && desc.block.z >= 1);
    assert!(desc.reg_count >= 1 && desc.reg_count <= 255);

    let mut qmd = [0u32; 64];

    // Word 6 (0x18): qmd_group_id (0x3f) | sm_global_caching_enable (bit 6) | semaphore_release_enable0 (bit 10)
    let mut w6: u32 = 0x0000_003f | (1 << 6);
    if desc.release0.is_some() {
        w6 |= 1 << 10;
    }
    qmd[6] = w6;

    // Word 7 (0x1C): invalidate texture header/sampler/data + shader data/instruction/constant caches (bits 26..31)
    qmd[7] = 0xfc00_0000;
    // Word 8 (0x20): 32-bit byte offset of bare SASS kernel from SET_PROGRAM_REGION base (0x0e_0000_0000)
    qmd[8] = desc.program_offset;
    // Word 11 (0x2C): FE_SYSMEMBAR (bit 14) | L1_SYSMEMBAR (bit 16) | CALL_LIMIT_NO_LIMIT (bit 26) | SAMPLER_VIA_HEADER (bit 30)
    qmd[11] = 0x4401_4000;

    // Words 12..13 (0x30..0x34): CTA Raster Grid Dimensions
    qmd[12] = desc.grid.x;
    qmd[13] = (desc.grid.y & 0xffff) | ((desc.grid.z & 0xffff) << 16);

    // Word 17 (0x44): Shared Memory Size in bytes (18-bit, 256-byte aligned; 0 if unused)
    let smem_aligned = if desc.shared_mem_bytes > 0 {
        (desc.shared_mem_bytes + 255) & !255
    } else {
        0
    };
    qmd[17] = smem_aligned & 0x3_ffff;

    // Words 18..19 (0x48..0x4C): QMD Version 1.7 (low byte 0x17: major=1, minor=7) + CTA Thread Block Dimensions
    qmd[18] = 0x0000_0017 | ((desc.block.x & 0xffff) << 16);
    qmd[19] = (desc.block.y & 0xffff) | ((desc.block.z & 0xffff) << 16);

    // Word 20 (0x50): Constant Buffer Valid bitmask (bits 7:0) | L1_CONFIGURATION = 48KB (3 << 29 = 0x6000_0000)
    let mut cb_valid: u32 = 1 << 0; // c[0x0] always valid
    if desc.cbank2_gpu_va.is_some() {
        cb_valid |= 1 << 2; // c[0x2] compiler literal constant bank
    }
    qmd[20] = cb_valid | (3 << 29);

    // Words 23..25 (0x5C..0x64): Hardware QMD RELEASE0 completion semaphore
    if let Some(rel) = desc.release0 {
        assert_eq!(
            rel.gpu_va & 0x3,
            0,
            "QMD release0 semaphore GPU VA must be 4-byte aligned"
        );
        qmd[23] = rel.gpu_va as u32;
        qmd[24] = 0x8000_0000 | (((rel.gpu_va >> 32) as u32) & 0xff);
        qmd[25] = rel.payload;
    }

    // Helper for CONSTANT_BUFFER_ADDR_{LOWER,UPPER}(i) at qmd[29 + i*2 ..= 30 + i*2] (clb1c0qmd.h):
    // upper[7:0] = va_hi, upper[14] = invalidate (0x4000), upper[31:15] = 17-bit size in bytes
    let encode_cbank = |va: u64, size: u32| -> (u32, u32) {
        assert_eq!(va & 0xff, 0, "Constant buffer GPU VA must be 256-byte aligned");
        let sz_aligned = ((size.max(256) + 255) & !255).min(65536);
        let lo = va as u32;
        let hi = (((va >> 32) as u32) & 0xff) | 0x4000 | ((sz_aligned & 0x1_ffff) << 15);
        (lo, hi)
    };

    let (cb0_lo, cb0_hi) = encode_cbank(desc.cbank0_gpu_va, desc.cbank0_size);
    qmd[29] = cb0_lo;
    qmd[30] = cb0_hi;

    if let Some((cb2_va, cb2_sz)) = desc.cbank2_gpu_va {
        let (cb2_lo, cb2_hi) = encode_cbank(cb2_va, cb2_sz);
        qmd[33] = cb2_lo;
        qmd[34] = cb2_hi;
    }

    // Word 45 (0xB4): shader_local_memory_low_size (bits 23:0) | barrier_count (bits 31:27)
    qmd[45] = (desc.barrier_count & 0x1f) << 27;
    // Word 46 (0xB8): shader_local_memory_high_size (bits 23:0) | register_count (bits 31:24)
    qmd[46] = (desc.reg_count & 0xff) << 24;
    // Word 47 (0xBC): shader_local_memory_crs_size (0x800) | sass_version (0x53 for GM20B SM 5.3)
    qmd[47] = 0x5300_0800;

    qmd
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_qmd_v01_07_bit_exact_against_gm20b_silicon_trace() {
        // Cross-check every critical word against live GM20B SUBMIT #301 capture:
        // grid=(2,1,1), block=(128,1,1), reg=8, prog_off=0x000a_4640, cbank0=0x0f_0014_0000 (0x1900 bytes)
        let desc = QmdLaunchDesc {
            program_offset: 0x000a_4640,
            program_gpu_va: 0x0e_000a_4640,
            grid: GridDim::d1(2),
            block: BlockDim::d1(128),
            reg_count: 8,
            shared_mem_bytes: 0,
            barrier_count: 0,
            cbank0_gpu_va: 0x0f_0014_0000,
            cbank0_size: 0x1900,
            cbank2_gpu_va: None,
            release0: Some(QmdReleaseSemaphore {
                gpu_va: 0x01_0004_7fbc,
                payload: 6,
            }),
        };
        let qmd = encode_qmd_v01_07(&desc);
        assert_eq!(qmd[6], 0x0000_047f);
        assert_eq!(qmd[7], 0xfc00_0000);
        assert_eq!(qmd[8], 0x000a_4640);
        assert_eq!(qmd[11], 0x4401_4000);
        assert_eq!(qmd[12], 0x0000_0002);
        assert_eq!(qmd[13], 0x0001_0001);
        assert_eq!(qmd[17], 0x0000_0000);
        assert_eq!(qmd[18], 0x0080_0017);
        assert_eq!(qmd[19], 0x0001_0001);
        assert_eq!(qmd[20], 0x6000_0001);
        assert_eq!(qmd[23], 0x0004_7fbc);
        assert_eq!(qmd[24], 0x8000_0001);
        assert_eq!(qmd[25], 0x0000_0006);
        assert_eq!(qmd[29], 0x0014_0000);
        assert_eq!(qmd[30], 0x0c80_400f);
        assert_eq!(qmd[45], 0x0000_0000);
        assert_eq!(qmd[46], 0x0800_0000);
        assert_eq!(qmd[47], 0x5300_0800);
    }
}
