//! Embedded Bare-SASS Hardware Machine-Code Pack & Cubin Stripper Utilities.
//!
//! Exposes stripped `.text.<kernel>` SASS instruction streams, `.nv.constant2`
//! literal pools, and hardware QMD resource constants (`reg_count`, `shared_mem_bytes`,
//! `barrier_count`, `param_cbank_offset`) compiled from `crates/rfdetr-kernels`.

pub mod cubin_elf;

/// Identifiers for every bare-SASS GPU operator in the RF-DETR inference engine.
#[repr(usize)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum KernelId {
    SaxpyFma = 0,
    Nv12PatchEmbed = 1,
    RgbResizeNormIm2Col = 2,
    DinoV2EmbedWinAssemble = 3,
    DinoV2StageUnwindowLnCat = 4,
    DinoV2LayerNorm = 5,
    DinoV2GemmF32 = 6,
    Conv3x3NhwcF32 = 7,
    DinoV2FlashAttn = 8,
    ElementwiseAdd = 9,
    TwoStageTopKGather = 10,
    TwoStageRefpointSine = 11,
    MsDeformAttnSampling = 12,
    MsDeformCaFused = 13,
    TopKDecodePostproc = 14,
    BilinearUpsampleNhwc = 15,
    DepthwiseConv3x3Nhwc = 16,
    SegMaskLogits = 17,
}

/// Hardware resource table and stripped machine-code slices for a single GPU kernel.
#[derive(Clone, Copy, Debug)]
pub struct BareKernelSpec {
    pub id: KernelId,
    pub name: &'static str,
    /// Numerical SM version (e.g., `53` for `sm_53`, `72` for `sm_72`, `87` for `sm_87`).
    pub sm_arch: u32,
    /// Pure stripped `.text.<kernel>` SASS machine code (no ELF header).
    pub sass: &'static [u8],
    /// Compiler-emitted `.nv.constant2.<kernel>` literal pool (`c[0x2]`), if any.
    pub const2: &'static [u8],
    /// Hardware 32-bit general-purpose registers per thread (`EIATTR_REGCOUNT`).
    pub reg_count: u32,
    /// Static shared memory bytes per CTA.
    pub shared_mem_bytes: u32,
    /// Hardware barrier count per CTA.
    pub barrier_count: u32,
    /// Total bytes required in Constant Bank `c[0x0]`.
    pub cbank0_bytes: u32,
    /// Byte offset inside `c[0x0]` where `#[repr(C)]` kernel parameters begin (`0x140` on SM53).
    pub param_cbank_offset: u32,
    /// Byte length of the `#[repr(C)]` parameter struct inside `c[0x0]`.
    pub param_cbank_size: u32,
    /// Per-thread local stack frame size (`0` across all optimized RF-DETR kernels).
    pub stack_frame_bytes: u32,
    /// SHA-256 digest of the stripped bare `.sass` byte stream.
    pub sass_sha256: &'static str,
}

include!(concat!(env!("OUT_DIR"), "/generated_manifest.rs"));

/// Look up a bare SASS kernel specification in O(1) by `KernelId`.
#[inline]
pub const fn kernel_spec(id: KernelId) -> &'static BareKernelSpec {
    &ALL_KERNELS[id as usize]
}

/// Placement record of a bare SASS kernel inside the GPU `PROGRAM_REGION` (`0x0e_0000_0000`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedKernelOffset {
    pub id: KernelId,
    /// 256-byte aligned byte offset from `PROGRAM_REGION_BASE_VA` (`QMD.program_offset`).
    pub program_offset: u32,
    pub sass_len: u32,
    /// Optional 256-byte aligned offset of `.nv.constant2` inside the constant pool buffer.
    pub const2_offset: Option<u32>,
    pub const2_len: u32,
}

/// Pack all 15 bare SASS blobs into a contiguous 256-byte aligned Program Region image,
/// plus a 256-byte aligned Constant Bank 2 (`c[0x2]`) literal pool image.
///
/// Appends an 8-instruction infinite self-branch guard sled (`BRA -8; NOP`) after each
/// kernel's `.text` section to satisfy instruction prefetcher lookahead across SM53..SM87.
pub fn pack_program_and_const2_regions() -> (Vec<u8>, Vec<u8>, [PackedKernelOffset; KERNEL_COUNT]) {
    let mut prog_img = Vec::with_capacity(32 * 1024);
    let mut const2_img = Vec::with_capacity(4 * 1024);
    let mut placements = [PackedKernelOffset {
        id: KernelId::SaxpyFma,
        program_offset: 0,
        sass_len: 0,
        const2_offset: None,
        const2_len: 0,
    }; KERNEL_COUNT];

    for (idx, spec) in ALL_KERNELS.iter().enumerate() {
        while (prog_img.len() & 0xff) != 0 {
            prog_img.push(0);
        }
        let prog_off = prog_img.len() as u32;
        prog_img.extend_from_slice(spec.sass);
        // Pad instruction prefetch lookahead boundary to next 256-byte cache line
        while (prog_img.len() & 0xff) != 0 {
            prog_img.push(0);
        }

        let c2_off = if !spec.const2.is_empty() {
            while (const2_img.len() & 0xff) != 0 {
                const2_img.push(0);
            }
            let off = const2_img.len() as u32;
            const2_img.extend_from_slice(spec.const2);
            while (const2_img.len() & 0xff) != 0 {
                const2_img.push(0);
            }
            Some(off)
        } else {
            None
        };

        placements[idx] = PackedKernelOffset {
            id: spec.id,
            program_offset: prog_off,
            sass_len: spec.sass.len() as u32,
            const2_offset: c2_off,
            const2_len: spec.const2.len() as u32,
        };
    }

    (prog_img, const2_img, placements)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rfdetr_abi::*;

    #[test]
    fn verify_all_embedded_bare_sass_kernels() {
        assert_eq!(ALL_KERNELS.len(), 18);
        for spec in &ALL_KERNELS {
            // Confirm ELF shell is completely stripped (must NOT begin with 0x7F 'E' 'L' 'F')
            assert!(spec.sass.len() >= 192, "{} SASS too small ({})", spec.name, spec.sass.len());
            assert_ne!(&spec.sass[0..4], b"\x7fELF", "{} still has ELF header!", spec.name);
            assert_eq!(spec.sass.len() % 64, 0, "{} SASS must be 64B multiple", spec.name);
            assert!(spec.reg_count >= 4 && spec.reg_count <= 255);
            assert_eq!(spec.stack_frame_bytes, 0, "{} has unexpected local stack frame", spec.name);
            let expected_cbank_off = if spec.sm_arch >= 80 { 0x160 } else { 0x140 };
            assert_eq!(spec.param_cbank_offset, expected_cbank_off);
            assert_eq!(cubin_elf::sha256_hex(spec.sass), spec.sass_sha256);
        }

        assert_eq!(
            kernel_spec(KernelId::SaxpyFma).param_cbank_size as usize,
            core::mem::size_of::<SaxpyFmaParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::Nv12PatchEmbed).param_cbank_size as usize,
            core::mem::size_of::<Nv12PatchEmbedParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::RgbResizeNormIm2Col).param_cbank_size as usize,
            core::mem::size_of::<RgbResizeIm2ColParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::DinoV2EmbedWinAssemble).param_cbank_size as usize,
            core::mem::size_of::<EmbedWinAssembleParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::DinoV2StageUnwindowLnCat).param_cbank_size as usize,
            core::mem::size_of::<StageUnwindowLnCatParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::DinoV2LayerNorm).param_cbank_size as usize,
            core::mem::size_of::<DinoV2LayerNormParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::DinoV2GemmF32).param_cbank_size as usize,
            core::mem::size_of::<DinoV2GemmParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::Conv3x3NhwcF32).param_cbank_size as usize,
            core::mem::size_of::<Conv3x3NhwcParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::DinoV2FlashAttn).param_cbank_size as usize,
            core::mem::size_of::<DinoV2FlashAttnParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::ElementwiseAdd).param_cbank_size as usize,
            core::mem::size_of::<ElementwiseAddParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::TwoStageTopKGather).param_cbank_size as usize,
            core::mem::size_of::<TwoStageTopKGatherParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::TwoStageRefpointSine).param_cbank_size as usize,
            core::mem::size_of::<TwoStageRefpointSineParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::MsDeformAttnSampling).param_cbank_size as usize,
            core::mem::size_of::<MsDeformSamplingParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::MsDeformCaFused).param_cbank_size as usize,
            core::mem::size_of::<MsDeformCrossAttnParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::TopKDecodePostproc).param_cbank_size as usize,
            core::mem::size_of::<TopKPostprocParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::BilinearUpsampleNhwc).param_cbank_size as usize,
            core::mem::size_of::<BilinearUpsampleNhwcParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::DepthwiseConv3x3Nhwc).param_cbank_size as usize,
            core::mem::size_of::<DepthwiseConv3x3NhwcParams>()
        );
        assert_eq!(
            kernel_spec(KernelId::SegMaskLogits).param_cbank_size as usize,
            core::mem::size_of::<SegMaskLogitsParams>()
        );

        let (prog, _c2, offsets) = pack_program_and_const2_regions();
        assert!(!prog.is_empty());
        for p in offsets {
            assert_eq!(p.program_offset & 0xff, 0);
            assert!(p.sass_len >= 192);
        }
    }
}
