//! Hardware Queue Meta Data (`QMD`) & Constant Bank (`c[0x0]`) Builder.
//!
//! Encodes bit-accurate 256-byte aligned QMD descriptors and 512-byte `c[0x0]`
//! constant banks directly in Unified Memory — bypassing `libcuda.so` completely:
//! - **QMD v01.07** (`MAXWELL_COMPUTE_B = 0xB1C0` / `PASCAL_COMPUTE_A = 0xC0C0`, e.g. Jetson Nano `GM20B sm_53`, TX2 `sm_62`)
//! - **QMD v02/v03 descriptor layout info** (`VOLTA_COMPUTE_A = 0xC3C0` Xavier `sm_72`, `AMPERE_COMPUTE_B = 0xC7C0` Orin `sm_87`)

use rfdetr_abi::smmu_map::{CBANK0_PARAM_OFFSET_SM53, CBANK0_PARAM_OFFSET_SM70, CBANK0_TOTAL_BYTES};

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

/// Populate the 512-byte NVIDIA Constant Bank `c[0x0]` image for Volta+ (`sm_70`..`sm_87`),
/// verified directly against live Tesla V100 (`GV100`, `0xC3C0`) silicon:
/// - `+0x00..0x0c`: `blockDim.{x, y, z}` (`u32 x 3`)
/// - `+0x0c..0x18`: `gridDim.{x, y, z}` (`u32 x 3`)
/// - `+0x18..0x20`: 64-bit `shared_mem_window_base` (`u64`)
/// - `+0x20..0x28`: 64-bit `local_mem_window_base` (`u64`)
/// - `+0x28..0x30`: local stack top (`0x00ff_fdc0`)
/// - `+0x160..`: raw `#[repr(C)]` kernel parameter struct bytes
pub fn build_cbank0_sm70(
    grid: GridDim,
    block: BlockDim,
    smem_window_base: u64,
    lmem_window_base: u64,
    param_bytes: &[u8],
) -> [u8; CBANK0_TOTAL_BYTES] {
    assert!(
        CBANK0_PARAM_OFFSET_SM70 + param_bytes.len() <= CBANK0_TOTAL_BYTES,
        "kernel #[repr(C)] params exceed 512B Volta c[0x0] slot"
    );
    let mut buf = [0u8; CBANK0_TOTAL_BYTES];

    fn put_u32(buf: &mut [u8], off: usize, val: u32) {
        buf[off..off + 4].copy_from_slice(&val.to_le_bytes());
    }
    fn put_u64(buf: &mut [u8], off: usize, val: u64) {
        buf[off..off + 8].copy_from_slice(&val.to_le_bytes());
    }

    put_u32(&mut buf, 0x00, block.x);
    put_u32(&mut buf, 0x04, block.y);
    put_u32(&mut buf, 0x08, block.z);
    put_u32(&mut buf, 0x0c, grid.x);
    put_u32(&mut buf, 0x10, grid.y);
    put_u32(&mut buf, 0x14, grid.z);
    put_u64(&mut buf, 0x18, smem_window_base);
    put_u64(&mut buf, 0x20, lmem_window_base);
    put_u32(&mut buf, 0x28, 0x00ff_fdc0);
    put_u32(&mut buf, 0x30, 0x0000_0001);

    buf[CBANK0_PARAM_OFFSET_SM70..CBANK0_PARAM_OFFSET_SM70 + param_bytes.len()]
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

/// Encode a 256-byte aligned **Volta QMD v02.02** (`[u32; 64]`, `VOLTA_COMPUTE_A = 0xC3C0`)
/// verified bit-for-bit against live Tesla V100-DGXS-16GB (`GV100 sm_70`) silicon.
pub fn encode_qmd_v02_02(desc: &QmdLaunchDesc, sm_arch: u32) -> [u32; 64] {
    assert_eq!(
        desc.program_gpu_va & 0x7f,
        0,
        "Volta QMD v02.02 program_gpu_va must be at least 128-byte aligned"
    );
    assert!(desc.grid.x >= 1 && desc.grid.y >= 1 && desc.grid.z >= 1);
    assert!(desc.block.x >= 1 && desc.block.y >= 1 && desc.block.z >= 1);
    assert!(desc.reg_count >= 1 && desc.reg_count <= 255);

    let mut qmd = [0u32; 64];

    // Word 4 (0x10): qmd_group_id (0x3f) | sm_global_caching_enable (1<<6) | release_enable0 (1<<10)
    let mut w4: u32 = 0x0000_003f | (1 << 6);
    if desc.release0.is_some() {
        w4 |= 1 << 10;
    }
    qmd[4] = w4;

    // Word 5 (0x14): invalidate texture header/sampler/data + shader data/constant caches
    qmd[5] = 0x3c00_0000;
    // Word 11 (0x2C): L1_SYSMEMBAR (1<<16) | CALL_LIMIT_NO_LIMIT (1<<26) | SAMPLER_VIA_HEADER (1<<30)
    qmd[11] = 0x4401_0000;

    // Words 12..14 (0x30..0x38): 32-bit CTA Grid X, 16-bit Grid Y, 16-bit Grid Z
    qmd[12] = desc.grid.x;
    qmd[13] = desc.grid.y & 0xffff;
    qmd[14] = desc.grid.z & 0xffff;

    // Word 17 (0x44): shared_memory_size[17:0] (256B aligned) | min_sm_config_shared_mem_size[24:18]
    //                 | max_sm_config_shared_mem_size[31:25] (25 => 96 KiB on Volta GV100)
    let smem_aligned = if desc.shared_mem_bytes > 0 {
        (desc.shared_mem_bytes + 255) & !255
    } else {
        0
    };
    let smem_cfg: u32 = if smem_aligned == 0 { 1 } else { 25 };
    qmd[17] = (25u32 << 25) | (smem_cfg << 18) | (smem_aligned & 0x3_ffff);

    // Words 18..19 (0x48..0x4C): QMD v02.02 (low byte 0x22: major=2, minor=2) + CTA Thread Block Dims
    qmd[18] = 0x0000_0022 | ((desc.block.x & 0xffff) << 16);
    qmd[19] = (desc.block.y & 0xffff) | ((desc.block.z & 0xffff) << 16);

    // Word 20 (0x50): cbank_valid[7:0] | register_count_v[16:8] | target_sm_config_shared_mem_size[23:17]
    let mut cb_valid: u32 = 1 << 0; // c[0x0]
    if desc.cbank2_gpu_va.is_some() {
        cb_valid |= 1 << 2; // c[0x2]
    }
    let reg_alloc = ((desc.reg_count.max(16) + 1) & !1).min(255);
    qmd[20] = cb_valid | ((reg_alloc & 0x1ff) << 8) | (smem_cfg << 17);

    // Words 23..25 (0x5C..0x64): Hardware QMD RELEASE0 completion semaphore (49-bit GPU VA)
    if let Some(rel) = desc.release0 {
        assert_eq!(rel.gpu_va & 0x3, 0, "QMD release0 semaphore GPU VA must be 4-byte aligned");
        qmd[23] = rel.gpu_va as u32;
        qmd[24] = 0x8000_0000 | (((rel.gpu_va >> 32) as u32) & 0x1_ffff);
        qmd[25] = rel.payload;
    }

    // Word 29 (0x74): barrier_count[31:27] | shader_local_memory_high_size[23:0]
    qmd[29] = (desc.barrier_count.max(1) & 0x1f) << 27;
    // Word 30 (0x78): shader_local_memory_crs_size = 0 (all bare-SASS kernels are zero-stack leaf
    // kernels without CALL/RET, avoiding libcuda's 250 MiB 80-SM CRS HBM2 reservation & SKEDCHECK05)
    qmd[30] = 0x0000_0000;
    // Word 31 (0x7C): sass_version (e.g. 0x70 for SM 7.0, 0x72 for SM 7.2)
    let sass_bcd = (((sm_arch / 10) & 0xf) << 4) | ((sm_arch % 10) & 0xf);
    qmd[31] = sass_bcd << 24;

    // Words 32..47 (0x80..0xBC): CONSTANT_BUFFER_ADDR_{LOWER,UPPER}(0..7) (49-bit VA, 16B size units):
    // upper[16:0] = va_hi, upper[18] = invalidate (1<<18), upper[31:19] = (size_bytes >> 4)
    let encode_cbank_v02 = |va: u64, size: u32| -> (u32, u32) {
        assert_eq!(va & 0xff, 0, "Constant buffer GPU VA must be 256-byte aligned");
        let sz_aligned = ((size.max(256) + 255) & !255).min(65536);
        let lo = va as u32;
        let hi = (((va >> 32) as u32) & 0x1_ffff)
            | (1 << 18)
            | (((sz_aligned >> 4) & 0x1fff) << 19);
        (lo, hi)
    };

    let (cb0_lo, cb0_hi) = encode_cbank_v02(desc.cbank0_gpu_va, desc.cbank0_size);
    qmd[32] = cb0_lo;
    qmd[33] = cb0_hi;

    if let Some((cb2_va, cb2_sz)) = desc.cbank2_gpu_va {
        let (cb2_lo, cb2_hi) = encode_cbank_v02(cb2_va, cb2_sz);
        qmd[36] = cb2_lo;
        qmd[37] = cb2_hi;
    }

    // Words 48..49 (0xC0..0xC4): Full 49-bit PROGRAM_ADDRESS_{LOWER,UPPER}
    qmd[48] = desc.program_gpu_va as u32;
    qmd[49] = ((desc.program_gpu_va >> 32) as u32) & 0x1_ffff;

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

    #[test]
    fn verify_qmd_v02_02_bit_exact_against_gv100_silicon_trace() {
        // Cross-check every critical word against live Tesla V100-DGXS-16GB (0xC3C0) capture:
        // grid=(11,2,1), block=(256,1,1), reg=44, smem=24576, bar=1, prog=0x7f12_2783_4100, cbank0=0x7f12_2623_0000 (0x1900B)
        let desc = QmdLaunchDesc {
            program_offset: 0,
            program_gpu_va: 0x0000_7f12_2783_4100,
            grid: GridDim { x: 11, y: 2, z: 1 },
            block: BlockDim::d1(256),
            reg_count: 44,
            shared_mem_bytes: 24576,
            barrier_count: 1,
            cbank0_gpu_va: 0x0000_7f12_2623_0000,
            cbank0_size: 0x1900,
            cbank2_gpu_va: None,
            release0: Some(QmdReleaseSemaphore {
                gpu_va: 0x0000_0002_06a0_7f74,
                payload: 6,
            }),
        };
        let qmd = encode_qmd_v02_02(&desc, 70);
        assert_eq!(qmd[4], 0x0000_047f);
        assert_eq!(qmd[5], 0x3c00_0000);
        assert_eq!(qmd[11], 0x4401_0000);
        assert_eq!(qmd[12], 0x0000_000b);
        assert_eq!(qmd[13], 0x0000_0002);
        assert_eq!(qmd[14], 0x0000_0001);
        assert_eq!(qmd[17], 0x3264_6000);
        assert_eq!(qmd[18], 0x0100_0022);
        assert_eq!(qmd[19], 0x0001_0001);
        assert_eq!(qmd[20], 0x0032_2c01); // bit 0 (c[0x0]) | (44 << 8) | (25 << 17)
        assert_eq!(qmd[23], 0x06a0_7f74);
        assert_eq!(qmd[24], 0x8000_0002);
        assert_eq!(qmd[25], 0x0000_0006);
        assert_eq!(qmd[29], 0x0800_0000);
        assert_eq!(qmd[30], 0x0000_0000);
        assert_eq!(qmd[31], 0x7000_0000);
        assert_eq!(qmd[32], 0x2623_0000);
        assert_eq!(qmd[33], 0x0c84_7f12);
        assert_eq!(qmd[48], 0x2783_4100);
        assert_eq!(qmd[49], 0x0000_7f12);
    }
}
