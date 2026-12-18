#![no_std]
#![cfg_attr(
    target_arch = "nvptx64",
    feature(abi_ptx, asm_experimental_arch)
)]

//! `#![no_std]` Pure Rust + Inline PTX GPU Kernels for `uncuda` (*Un-CUDA your GPU*).
//!
//! Covers the entire official `RF-DETR` (`DINOv2-Windowed` + `C2f Projector` +
//! `Two-Stage Proposal Selection` + `Shallow Deformable Decoder` + `NMS-Free Top-K`)
//! operator graph with 0 stack spill (`stack_frame_bytes == 0`).

use rfdetr_abi::{
    BilinearUpsampleNhwcParams, Conv3x3NhwcParams, DepthwiseConv3x3NhwcParams,
    DinoV2FlashAttnParams, DinoV2GemmParams, DinoV2LayerNormParams, ElementwiseAddParams,
    EmbedWinAssembleParams, MAX_TOPK_DETECTIONS, MsDeformCrossAttnParams, MsDeformSamplingParams,
    Nv12PatchEmbedParams, RgbResizeIm2ColParams, SaxpyFmaParams, SegMaskLogitsParams,
    StageUnwindowLnCatParams, TOPK_OUTPUT_MAGIC, TopKDetection, TopKOutputPage, TopKPostprocParams,
    TwoStageRefpointSineParams, TwoStageTopKGatherParams,
};

#[cfg(target_arch = "nvptx64")]
#[panic_handler]
fn panic(_info: &core::panic::PanicInfo) -> ! {
    unsafe {
        core::arch::asm!("trap;", options(noreturn));
    }
}

// Static module-scope PTX shared-memory tiles (only allocated by `ptxas` for entry kernels
// that explicitly reference `smem_tile_a` / `smem_tile_b` via `ld.shared` / `st.shared`).
// Padded stride `33` (`32 * 33 * 4 = 4224` -> `4352` bytes) eliminates 32-way bank conflicts.
#[cfg(target_arch = "nvptx64")]
core::arch::global_asm!(
    ".shared .align 16 .b8 smem_tile_a[4608];\n\
     .shared .align 16 .b8 smem_tile_b[4608];\n\
     .shared .align 16 .b8 smem_fa_q[9216];"
);

/// Low-level inline PTX hardware intrinsics (`LDG.E.CI`, `STG.E`, `FFMA`, Shared Memory,
/// `BAR.SYNC`, Warp Shuffle, Special Function Unit `EX2`/`SIN`/`COS`/`RSQRT`/`RCP`, and `MMA`).
#[cfg(target_arch = "nvptx64")]
pub mod ptx {
    use core::arch::asm;

    #[inline(always)]
    pub unsafe fn tid_x() -> u32 {
        let r: u32;
        unsafe { asm!("mov.u32 {}, %tid.x;", out(reg32) r, options(nostack, nomem)) };
        r
    }

    #[inline(always)]
    pub unsafe fn tid_y() -> u32 {
        let r: u32;
        unsafe { asm!("mov.u32 {}, %tid.y;", out(reg32) r, options(nostack, nomem)) };
        r
    }

    #[inline(always)]
    pub unsafe fn ctaid_x() -> u32 {
        let r: u32;
        unsafe { asm!("mov.u32 {}, %ctaid.x;", out(reg32) r, options(nostack, nomem)) };
        r
    }

    #[inline(always)]
    pub unsafe fn ctaid_y() -> u32 {
        let r: u32;
        unsafe { asm!("mov.u32 {}, %ctaid.y;", out(reg32) r, options(nostack, nomem)) };
        r
    }

    #[inline(always)]
    pub unsafe fn nctaid_x() -> u32 {
        let r: u32;
        unsafe { asm!("mov.u32 {}, %nctaid.x;", out(reg32) r, options(nostack, nomem)) };
        r
    }

    #[inline(always)]
    pub unsafe fn nctaid_y() -> u32 {
        let r: u32;
        unsafe { asm!("mov.u32 {}, %nctaid.y;", out(reg32) r, options(nostack, nomem)) };
        r
    }

    #[inline(always)]
    pub unsafe fn ntid_x() -> u32 {
        let r: u32;
        unsafe { asm!("mov.u32 {}, %ntid.x;", out(reg32) r, options(nostack, nomem)) };
        r
    }

    #[inline(always)]
    pub unsafe fn ntid_y() -> u32 {
        let r: u32;
        unsafe { asm!("mov.u32 {}, %ntid.y;", out(reg32) r, options(nostack, nomem)) };
        r
    }

    #[inline(always)]
    pub unsafe fn bar_sync_0() {
        unsafe { asm!("bar.sync 0;", options(nostack)) };
    }

    #[inline(always)]
    pub unsafe fn bar_warp_sync() {
        unsafe { asm!("bar.warp.sync 0xffffffff;", options(nostack)) };
    }

    #[inline(always)]
    pub unsafe fn smem_a_store_f32(byte_off: u32, val: f32) {
        let bits = val.to_bits();
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_a;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tst.shared.b32 [%sm_p], {v};\n\t}}",
                off = in(reg32) byte_off,
                v = in(reg32) bits,
                options(nostack)
            );
        }
    }

    #[inline(always)]
    pub unsafe fn smem_a_load_f32(byte_off: u32) -> f32 {
        let bits: u32;
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_a;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tld.shared.b32 {v}, [%sm_p];\n\t}}",
                v = out(reg32) bits,
                off = in(reg32) byte_off,
                options(nostack, readonly)
            );
        }
        f32::from_bits(bits)
    }

    #[inline(always)]
    pub unsafe fn smem_b_store_f32(byte_off: u32, val: f32) {
        let bits = val.to_bits();
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_b;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tst.shared.b32 [%sm_p], {v};\n\t}}",
                off = in(reg32) byte_off,
                v = in(reg32) bits,
                options(nostack)
            );
        }
    }

    #[inline(always)]
    pub unsafe fn smem_b_load_f32(byte_off: u32) -> f32 {
        let bits: u32;
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_b;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tld.shared.b32 {v}, [%sm_p];\n\t}}",
                v = out(reg32) bits,
                off = in(reg32) byte_off,
                options(nostack, readonly)
            );
        }
        f32::from_bits(bits)
    }

    #[inline(always)]
    pub unsafe fn smem_b_store_u32(byte_off: u32, val: u32) {
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_b;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tst.shared.u32 [%sm_p], {v};\n\t}}",
                off = in(reg32) byte_off,
                v = in(reg32) val,
                options(nostack)
            );
        }
    }

    #[inline(always)]
    pub unsafe fn smem_b_load_u32(byte_off: u32) -> u32 {
        let val: u32;
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_b;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tld.shared.u32 {v}, [%sm_p];\n\t}}",
                v = out(reg32) val,
                off = in(reg32) byte_off,
                options(nostack, readonly)
            );
        }
        val
    }

    /// Vectorized 128-bit (`LDS.128`) shared-memory `v4.f32` load from `smem_tile_a` (`byte_off` must be 16B aligned).
    #[inline(always)]
    pub unsafe fn smem_a_load_v4(byte_off: u32) -> (f32, f32, f32, f32) {
        let (x, y, z, w): (u32, u32, u32, u32);
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_a;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tld.shared.v4.b32 {{{x}, {y}, {z}, {w}}}, [%sm_p];\n\t}}",
                x = out(reg32) x,
                y = out(reg32) y,
                z = out(reg32) z,
                w = out(reg32) w,
                off = in(reg32) byte_off,
                options(nostack, readonly)
            );
        }
        (f32::from_bits(x), f32::from_bits(y), f32::from_bits(z), f32::from_bits(w))
    }

    /// Vectorized 128-bit (`LDS.128`) shared-memory `v4.f32` load from `smem_tile_b` (`byte_off` must be 16B aligned).
    #[inline(always)]
    pub unsafe fn smem_b_load_v4(byte_off: u32) -> (f32, f32, f32, f32) {
        let (x, y, z, w): (u32, u32, u32, u32);
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_b;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tld.shared.v4.b32 {{{x}, {y}, {z}, {w}}}, [%sm_p];\n\t}}",
                x = out(reg32) x,
                y = out(reg32) y,
                z = out(reg32) z,
                w = out(reg32) w,
                off = in(reg32) byte_off,
                options(nostack, readonly)
            );
        }
        (f32::from_bits(x), f32::from_bits(y), f32::from_bits(z), f32::from_bits(w))
    }

    /// Vectorized 128-bit (`STS.128`) shared-memory `v4.f32` store to `smem_tile_a` (`byte_off` must be 16B aligned).
    #[inline(always)]
    pub unsafe fn smem_a_store_v4(byte_off: u32, v: (f32, f32, f32, f32)) {
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_a;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tst.shared.v4.b32 [%sm_p], {{{x}, {y}, {z}, {w}}};\n\t}}",
                off = in(reg32) byte_off,
                x = in(reg32) v.0.to_bits(),
                y = in(reg32) v.1.to_bits(),
                z = in(reg32) v.2.to_bits(),
                w = in(reg32) v.3.to_bits(),
                options(nostack)
            );
        }
    }

    /// Vectorized 128-bit (`STS.128`) shared-memory `v4.f32` store to `smem_tile_b` (`byte_off` must be 16B aligned).
    #[inline(always)]
    pub unsafe fn smem_b_store_v4(byte_off: u32, v: (f32, f32, f32, f32)) {
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_b;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tst.shared.v4.b32 [%sm_p], {{{x}, {y}, {z}, {w}}};\n\t}}",
                off = in(reg32) byte_off,
                x = in(reg32) v.0.to_bits(),
                y = in(reg32) v.1.to_bits(),
                z = in(reg32) v.2.to_bits(),
                w = in(reg32) v.3.to_bits(),
                options(nostack)
            );
        }
    }

    /// Vectorized 64-bit (`LDG.E.CI.64`) load of 4 packed IEEE-754 `f16` weights + hardware `F2F.F32.F16` unpack.
    #[inline(always)]
    pub unsafe fn ldg_f16x4_to_f32x4(addr: u64) -> (f32, f32, f32, f32) {
        let (w0, w1): (u32, u32);
        let (x, y, z, w): (u32, u32, u32, u32);
        unsafe {
            asm!(
                "ld.global.nc.v2.u32 {{{w0}, {w1}}}, [{addr}];",
                w0 = out(reg32) w0,
                w1 = out(reg32) w1,
                addr = in(reg64) addr,
                options(nostack, readonly)
            );
            asm!(
                "{{\n\t\
                 .reg .b16 %h0, %h1, %h2, %h3;\n\t\
                 mov.b32 {{%h0, %h1}}, {w0};\n\t\
                 mov.b32 {{%h2, %h3}}, {w1};\n\t\
                 cvt.f32.f16 {x}, %h0;\n\t\
                 cvt.f32.f16 {y}, %h1;\n\t\
                 cvt.f32.f16 {z}, %h2;\n\t\
                 cvt.f32.f16 {w}, %h3;\n\t\
                 }}",
                w0 = in(reg32) w0,
                w1 = in(reg32) w1,
                x = out(reg32) x,
                y = out(reg32) y,
                z = out(reg32) z,
                w = out(reg32) w,
                options(nostack, nomem)
            );
        }
        (f32::from_bits(x), f32::from_bits(y), f32::from_bits(z), f32::from_bits(w))
    }

    #[inline(always)]
    pub unsafe fn smem_q_store_f32(byte_off: u32, val: f32) {
        let bits = val.to_bits();
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_fa_q;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tst.shared.b32 [%sm_p], {v};\n\t}}",
                off = in(reg32) byte_off,
                v = in(reg32) bits,
                options(nostack)
            );
        }
    }

    #[inline(always)]
    pub unsafe fn smem_q_load_f32(byte_off: u32) -> f32 {
        let bits: u32;
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_fa_q;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tld.shared.b32 {v}, [%sm_p];\n\t}}",
                v = out(reg32) bits,
                off = in(reg32) byte_off,
                options(nostack, readonly)
            );
        }
        f32::from_bits(bits)
    }

    /// Vectorized 128-bit (`STS.128`) shared-memory `v4.f32` store to `smem_fa_q` (`byte_off` must be 16B aligned).
    #[inline(always)]
    pub unsafe fn smem_q_store_v4(byte_off: u32, v: (f32, f32, f32, f32)) {
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_fa_q;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tst.shared.v4.b32 [%sm_p], {{{x}, {y}, {z}, {w}}};\n\t}}",
                off = in(reg32) byte_off,
                x = in(reg32) v.0.to_bits(),
                y = in(reg32) v.1.to_bits(),
                z = in(reg32) v.2.to_bits(),
                w = in(reg32) v.3.to_bits(),
                options(nostack)
            );
        }
    }

    /// Vectorized 128-bit (`LDS.128`) shared-memory `v4.f32` load from `smem_fa_q` (`byte_off` must be 16B aligned).
    #[inline(always)]
    pub unsafe fn smem_q_load_v4(byte_off: u32) -> (f32, f32, f32, f32) {
        let (x, y, z, w): (u32, u32, u32, u32);
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_fa_q;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tld.shared.v4.b32 {{{x}, {y}, {z}, {w}}}, [%sm_p];\n\t}}",
                x = out(reg32) x,
                y = out(reg32) y,
                z = out(reg32) z,
                w = out(reg32) w,
                off = in(reg32) byte_off,
                options(nostack, readonly)
            );
        }
        (f32::from_bits(x), f32::from_bits(y), f32::from_bits(z), f32::from_bits(w))
    }

    /// Vectorized 128-bit (`LDG.E.CI.128`) global `v4.f32` load (`addr` must be 16B aligned).
    #[inline(always)]
    pub unsafe fn ldg_v4_f32(addr: u64) -> (f32, f32, f32, f32) {
        let (x, y, z, w): (u32, u32, u32, u32);
        unsafe {
            asm!(
                "ld.global.nc.v4.b32 {{{x}, {y}, {z}, {w}}}, [{addr}];",
                x = out(reg32) x,
                y = out(reg32) y,
                z = out(reg32) z,
                w = out(reg32) w,
                addr = in(reg64) addr,
                options(nostack, readonly)
            );
        }
        (f32::from_bits(x), f32::from_bits(y), f32::from_bits(z), f32::from_bits(w))
    }

    /// Vectorized 128-bit (`STG.E.128`) global `v4.f32` store (`addr` must be 16B aligned).
    #[inline(always)]
    pub unsafe fn stg_v4_f32(addr: u64, v: (f32, f32, f32, f32)) {
        unsafe {
            asm!(
                "st.global.v4.b32 [{addr}], {{{x}, {y}, {z}, {w}}};",
                addr = in(reg64) addr,
                x = in(reg32) v.0.to_bits(),
                y = in(reg32) v.1.to_bits(),
                z = in(reg32) v.2.to_bits(),
                w = in(reg32) v.3.to_bits(),
                options(nostack)
            );
        }
    }

    /// Vectorized 128-bit (`LDG.E.CI.128`) global `v4.u32` (`8 x f16`) load (`addr` must be 16B aligned).
    #[inline(always)]
    pub unsafe fn ldg_v4_u32(addr: u64) -> (u32, u32, u32, u32) {
        let (x, y, z, w): (u32, u32, u32, u32);
        unsafe {
            asm!(
                "ld.global.nc.v4.u32 {{{x}, {y}, {z}, {w}}}, [{addr}];",
                x = out(reg32) x,
                y = out(reg32) y,
                z = out(reg32) z,
                w = out(reg32) w,
                addr = in(reg64) addr,
                options(nostack, readonly)
            );
        }
        (x, y, z, w)
    }

    /// Convert `f32 -> f16` (`cvt.rn.f16.f32`) and store directly into `smem_tile_a` (`2B` aligned).
    #[inline(always)]
    pub unsafe fn smem_a_store_f16_from_f32(byte_off: u32, val: f32) {
        unsafe {
            asm!(
                "{{\n\t\
                 .reg .b16 %h;\n\t\
                 .reg .u32 %sm_p;\n\t\
                 cvt.rn.f16.f32 %h, {v};\n\t\
                 mov.u32 %sm_p, smem_tile_a;\n\t\
                 add.u32 %sm_p, %sm_p, {off};\n\t\
                 st.shared.b16 [%sm_p], %h;\n\t\
                 }}",
                off = in(reg32) byte_off,
                v = in(reg32) val.to_bits(),
                options(nostack)
            );
        }
    }

    #[inline(always)]
    pub unsafe fn pack_f32x2_to_f16x2(a: f32, b: f32) -> u32 {
        let out: u32;
        unsafe {
            asm!(
                "{{\n\t\
                 .reg .b16 %h0, %h1;\n\t\
                 cvt.rn.f16.f32 %h0, {a};\n\t\
                 cvt.rn.f16.f32 %h1, {b};\n\t\
                 mov.b32 {out}, {{%h0, %h1}};\n\t\
                 }}",
                a = in(reg32) a.to_bits(),
                b = in(reg32) b.to_bits(),
                out = out(reg32) out,
                options(nostack, nomem)
            );
        }
        out
    }

    #[inline(always)]
    pub unsafe fn unpack_f16x2_to_f32x2(pair: u32) -> (f32, f32) {
        let (x, y): (u32, u32);
        unsafe {
            asm!(
                "{{\n\t\
                 .reg .b16 %h0, %h1;\n\t\
                 mov.b32 {{%h0, %h1}}, {p};\n\t\
                 cvt.f32.f16 {x}, %h0;\n\t\
                 cvt.f32.f16 {y}, %h1;\n\t\
                 }}",
                p = in(reg32) pair,
                x = out(reg32) x,
                y = out(reg32) y,
                options(nostack, nomem)
            );
        }
        (f32::from_bits(x), f32::from_bits(y))
    }

    #[inline(always)]
    pub unsafe fn smem_a_load_v2_u32(byte_off: u32) -> (u32, u32) {
        let (x, y): (u32, u32);
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_a;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tld.shared.v2.u32 {{{x}, {y}}}, [%sm_p];\n\t}}",
                x = out(reg32) x,
                y = out(reg32) y,
                off = in(reg32) byte_off,
                options(nostack, readonly)
            );
        }
        (x, y)
    }

    #[inline(always)]
    pub unsafe fn smem_a_store_v2_u32(byte_off: u32, v: (u32, u32)) {
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_a;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tst.shared.v2.u32 [%sm_p], {{{x}, {y}}};\n\t}}",
                off = in(reg32) byte_off,
                x = in(reg32) v.0,
                y = in(reg32) v.1,
                options(nostack)
            );
        }
    }

    #[inline(always)]
    pub unsafe fn smem_b_store_v2_u32(byte_off: u32, v: (u32, u32)) {
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_b;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tst.shared.v2.u32 [%sm_p], {{{x}, {y}}};\n\t}}",
                off = in(reg32) byte_off,
                x = in(reg32) v.0,
                y = in(reg32) v.1,
                options(nostack)
            );
        }
    }

    #[inline(always)]
    pub unsafe fn smem_b_store_v4_u32(byte_off: u32, v: (u32, u32, u32, u32)) {
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_b;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tst.shared.v4.u32 [%sm_p], {{{x}, {y}, {z}, {w}}};\n\t}}",
                off = in(reg32) byte_off,
                x = in(reg32) v.0,
                y = in(reg32) v.1,
                z = in(reg32) v.2,
                w = in(reg32) v.3,
                options(nostack)
            );
        }
    }

    #[inline(always)]
    pub unsafe fn smem_b_load_v4_u32(byte_off: u32) -> (u32, u32, u32, u32) {
        let (x, y, z, w): (u32, u32, u32, u32);
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_tile_b;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tld.shared.v4.u32 {{{x}, {y}, {z}, {w}}}, [%sm_p];\n\t}}",
                x = out(reg32) x,
                y = out(reg32) y,
                z = out(reg32) z,
                w = out(reg32) w,
                off = in(reg32) byte_off,
                options(nostack, readonly)
            );
        }
        (x, y, z, w)
    }

    #[inline(always)]
    pub unsafe fn smem_q_store_v2_u32(byte_off: u32, v: (u32, u32)) {
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_fa_q;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tst.shared.v2.u32 [%sm_p], {{{x}, {y}}};\n\t}}",
                off = in(reg32) byte_off,
                x = in(reg32) v.0,
                y = in(reg32) v.1,
                options(nostack)
            );
        }
    }

    #[inline(always)]
    pub unsafe fn smem_q_load_v4_u32(byte_off: u32) -> (u32, u32, u32, u32) {
        let (x, y, z, w): (u32, u32, u32, u32);
        unsafe {
            asm!(
                "{{\n\t.reg .u32 %sm_p;\n\tmov.u32 %sm_p, smem_fa_q;\n\tadd.u32 %sm_p, %sm_p, {off};\n\tld.shared.v4.u32 {{{x}, {y}, {z}, {w}}}, [%sm_p];\n\t}}",
                x = out(reg32) x,
                y = out(reg32) y,
                z = out(reg32) z,
                w = out(reg32) w,
                off = in(reg32) byte_off,
                options(nostack, readonly)
            );
        }
        (x, y, z, w)
    }

    /// Dual-row `2 x 8` FP16 (`8 x HFMA2`, 32 FLOPs) outer product on Maxwell `sm_53`.
    /// Assembles directly to 8 back-to-back `HFMA2 Rd, Ra.H0_H0 / Ra.H1_H1, Rb, Rc` instructions (`0` `PRMT`s!).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn hfma2_2x4(
        a_pair: u32,
        b0: u32,
        b1: u32,
        b2: u32,
        b3: u32,
        r0_0: &mut u32,
        r0_1: &mut u32,
        r0_2: &mut u32,
        r0_3: &mut u32,
        r1_0: &mut u32,
        r1_1: &mut u32,
        r1_2: &mut u32,
        r1_3: &mut u32,
    ) {
        unsafe {
            asm!(
                "{{\n\t\
                 .reg .b16 %ha0, %ha1;\n\t\
                 .reg .b32 %ar0, %ar1;\n\t\
                 mov.b32 {{%ha0, %ha1}}, {ap};\n\t\
                 mov.b32 %ar0, {{%ha0, %ha0}};\n\t\
                 mov.b32 %ar1, {{%ha1, %ha1}};\n\t\
                 fma.rn.f16x2 {c00}, %ar0, {b0}, {c00};\n\t\
                 fma.rn.f16x2 {c01}, %ar0, {b1}, {c01};\n\t\
                 fma.rn.f16x2 {c02}, %ar0, {b2}, {c02};\n\t\
                 fma.rn.f16x2 {c03}, %ar0, {b3}, {c03};\n\t\
                 fma.rn.f16x2 {c10}, %ar1, {b0}, {c10};\n\t\
                 fma.rn.f16x2 {c11}, %ar1, {b1}, {c11};\n\t\
                 fma.rn.f16x2 {c12}, %ar1, {b2}, {c12};\n\t\
                 fma.rn.f16x2 {c13}, %ar1, {b3}, {c13};\n\t\
                 }}",
                ap = in(reg32) a_pair,
                b0 = in(reg32) b0,
                b1 = in(reg32) b1,
                b2 = in(reg32) b2,
                b3 = in(reg32) b3,
                c00 = inout(reg32) *r0_0,
                c01 = inout(reg32) *r0_1,
                c02 = inout(reg32) *r0_2,
                c03 = inout(reg32) *r0_3,
                c10 = inout(reg32) *r1_0,
                c11 = inout(reg32) *r1_1,
                c12 = inout(reg32) *r1_2,
                c13 = inout(reg32) *r1_3,
                options(nostack, nomem)
            );
        }
    }

    /// Accumulate 8 `f16` dot-product terms (`4 x HFMA2`) into a paired `f16x2` accumulator.
    #[inline(always)]
    pub unsafe fn hfma2_dot8(
        q: (u32, u32, u32, u32),
        k: (u32, u32, u32, u32),
        mut acc: u32,
    ) -> u32 {
        unsafe {
            asm!(
                "fma.rn.f16x2 {acc}, {q0}, {k0}, {acc};\n\t\
                 fma.rn.f16x2 {acc}, {q1}, {k1}, {acc};\n\t\
                 fma.rn.f16x2 {acc}, {q2}, {k2}, {acc};\n\t\
                 fma.rn.f16x2 {acc}, {q3}, {k3}, {acc};",
                acc = inout(reg32) acc,
                q0 = in(reg32) q.0,
                q1 = in(reg32) q.1,
                q2 = in(reg32) q.2,
                q3 = in(reg32) q.3,
                k0 = in(reg32) k.0,
                k1 = in(reg32) k.1,
                k2 = in(reg32) k.2,
                k3 = in(reg32) k.3,
                options(nostack, nomem)
            );
        }
        acc
    }

    #[inline(always)]
    pub unsafe fn halfwarp_allreduce_max_f32(mut val: f32) -> f32 {
        unsafe {
            let v8 = warp_shfl_xor_f32(val, 8);
            if v8 > val {
                val = v8;
            }
            let v4 = warp_shfl_xor_f32(val, 4);
            if v4 > val {
                val = v4;
            }
            let v2 = warp_shfl_xor_f32(val, 2);
            if v2 > val {
                val = v2;
            }
            let v1 = warp_shfl_xor_f32(val, 1);
            if v1 > val {
                val = v1;
            }
        }
        val
    }

    #[inline(always)]
    pub unsafe fn halfwarp_allreduce_sum_f32(mut val: f32) -> f32 {
        unsafe {
            val += warp_shfl_xor_f32(val, 8);
            val += warp_shfl_xor_f32(val, 4);
            val += warp_shfl_xor_f32(val, 2);
            val += warp_shfl_xor_f32(val, 1);
        }
        val
    }

    /// Non-coherent read-only cache global `f32` load (`LDG.E.CI`).
    #[inline(always)]
    pub unsafe fn ldg_f32(addr: u64) -> f32 {
        let bits: u32;
        unsafe {
            asm!(
                "ld.global.nc.b32 {out}, [{addr}];",
                out = out(reg32) bits,
                addr = in(reg64) addr,
                options(nostack, readonly)
            );
        }
        f32::from_bits(bits)
    }

    /// Non-coherent read-only cache global `u32` load (`LDG.E.CI`).
    #[inline(always)]
    pub unsafe fn ldg_u32(addr: u64) -> u32 {
        let val: u32;
        unsafe {
            asm!(
                "ld.global.nc.u32 {out}, [{addr}];",
                out = out(reg32) val,
                addr = in(reg64) addr,
                options(nostack, readonly)
            );
        }
        val
    }

    /// Non-coherent read-only cache global `u8` load (`LDG.E.CI.U8`).
    #[inline(always)]
    pub unsafe fn ldg_u8(addr: u64) -> u32 {
        let val: u32;
        unsafe {
            asm!(
                "ld.global.nc.u8 {out}, [{addr}];",
                out = out(reg32) val,
                addr = in(reg64) addr,
                options(nostack, readonly)
            );
        }
        val
    }

    /// Explicit global `f32` store (`STG.E`).
    #[inline(always)]
    pub unsafe fn stg_f32(addr: u64, val: f32) {
        let bits = val.to_bits();
        unsafe {
            asm!(
                "st.global.b32 [{addr}], {val};",
                addr = in(reg64) addr,
                val = in(reg32) bits,
                options(nostack)
            );
        }
    }

    /// Explicit global `u32` store (`STG.E`).
    #[inline(always)]
    pub unsafe fn stg_u32(addr: u64, val: u32) {
        unsafe {
            asm!(
                "st.global.u32 [{addr}], {val};",
                addr = in(reg64) addr,
                val = in(reg32) val,
                options(nostack)
            );
        }
    }

    /// System/GPU-wide memory fence + write-through `u32` store for CPU unified memory visibility.
    #[inline(always)]
    pub unsafe fn stg_release_sys_u32(addr: u64, val: u32) {
        unsafe {
            asm!(
                "membar.sys;\n\tst.global.wt.u32 [{addr}], {val};",
                addr = in(reg64) addr,
                val = in(reg32) val,
                options(nostack)
            );
        }
    }

    /// Hardware IEEE-754 round-to-nearest-even fused multiply-add (`FFMA`).
    #[inline(always)]
    pub unsafe fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
        let out_bits: u32;
        unsafe {
            asm!(
                "fma.rn.f32 {d}, {a}, {b}, {c};",
                d = out(reg32) out_bits,
                a = in(reg32) a.to_bits(),
                b = in(reg32) b.to_bits(),
                c = in(reg32) c.to_bits(),
                options(nostack, nomem)
            );
        }
        f32::from_bits(out_bits)
    }

    /// SFU reciprocal with 1 Newton-Raphson FMA refinement (`~23-bit` mantissa accuracy).
    #[inline(always)]
    pub unsafe fn rcp_f32(x: f32) -> f32 {
        let y_bits: u32;
        unsafe {
            asm!(
                "rcp.approx.f32 {y}, {x};",
                y = out(reg32) y_bits,
                x = in(reg32) x.to_bits(),
                options(nostack, nomem)
            );
        }
        let y = f32::from_bits(y_bits);
        let err = unsafe { fma_f32(-x, y, 1.0) };
        unsafe { fma_f32(y, err, y) }
    }

    /// SFU reciprocal square root with 1 Newton-Raphson refinement.
    #[inline(always)]
    pub unsafe fn rsqrt_f32(x: f32) -> f32 {
        let y_bits: u32;
        unsafe {
            asm!(
                "rsqrt.approx.f32 {y}, {x};",
                y = out(reg32) y_bits,
                x = in(reg32) x.to_bits(),
                options(nostack, nomem)
            );
        }
        let y = f32::from_bits(y_bits);
        let half_x = 0.5 * x;
        let y2 = y * y;
        let term = unsafe { fma_f32(-half_x, y2, 1.5) };
        y * term
    }

    /// SFU base-2 exponential (`ex2.approx.f32`).
    #[inline(always)]
    pub unsafe fn exp2_f32(x: f32) -> f32 {
        let clamped = if x < -126.0 {
            -126.0
        } else if x > 126.0 {
            126.0
        } else {
            x
        };
        let out_bits: u32;
        unsafe {
            asm!(
                "ex2.approx.f32 {y}, {x};",
                y = out(reg32) out_bits,
                x = in(reg32) clamped.to_bits(),
                options(nostack, nomem)
            );
        }
        f32::from_bits(out_bits)
    }

    /// Natural exponential `e^x` via SFU `ex2.approx.f32`.
    #[inline(always)]
    pub unsafe fn exp_f32(x: f32) -> f32 {
        const LOG2_E: f32 = 1.4426950408889634;
        unsafe { exp2_f32(x * LOG2_E) }
    }

    /// Hardware SFU sine (`sin.approx.f32`).
    #[inline(always)]
    pub unsafe fn sin_f32(x: f32) -> f32 {
        let out_bits: u32;
        unsafe {
            asm!(
                "sin.approx.f32 {y}, {x};",
                y = out(reg32) out_bits,
                x = in(reg32) x.to_bits(),
                options(nostack, nomem)
            );
        }
        f32::from_bits(out_bits)
    }

    /// Hardware SFU cosine (`cos.approx.f32`).
    #[inline(always)]
    pub unsafe fn cos_f32(x: f32) -> f32 {
        let out_bits: u32;
        unsafe {
            asm!(
                "cos.approx.f32 {y}, {x};",
                y = out(reg32) out_bits,
                x = in(reg32) x.to_bits(),
                options(nostack, nomem)
            );
        }
        f32::from_bits(out_bits)
    }

    #[inline(always)]
    pub unsafe fn sigmoid_f32(x: f32) -> f32 {
        let e = unsafe { exp_f32(-x) };
        unsafe { rcp_f32(1.0 + e) }
    }

    #[inline(always)]
    pub unsafe fn silu_f32(x: f32) -> f32 {
        x * unsafe { sigmoid_f32(x) }
    }

    /// Exact (`erf`) GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`) matching HuggingFace/PyTorch `nn.GELU()`.
    /// Uses Abramowitz & Stegun 7.1.26 rational approximation (`max_abs_err < 1.5e-7`).
    #[inline(always)]
    pub unsafe fn gelu_f32(x: f32) -> f32 {
        const INV_SQRT2: f32 = 0.7071067811865475;
        let z = x * INV_SQRT2;
        let sign = if z < 0.0 { -1.0f32 } else { 1.0f32 };
        let az = if z < 0.0 { -z } else { z };
        let t = unsafe { rcp_f32(fma_f32(0.3275911, az, 1.0)) };
        let mut p = 1.061405429f32;
        p = unsafe { fma_f32(p, t, -1.453152027) };
        p = unsafe { fma_f32(p, t, 1.421413741) };
        p = unsafe { fma_f32(p, t, -0.284496736) };
        p = unsafe { fma_f32(p, t, 0.254829592) };
        p *= t;
        let exp_neg_z2 = unsafe { exp_f32(-(az * az)) };
        let erf_val = sign * unsafe { fma_f32(-p, exp_neg_z2, 1.0) };
        0.5 * x * (1.0 + erf_val)
    }

    #[inline(always)]
    pub unsafe fn apply_act(x: f32, act_mode: u32) -> f32 {
        match act_mode {
            1 => unsafe { gelu_f32(x) },
            2 => {
                if x > 0.0 {
                    x
                } else {
                    0.0
                }
            }
            3 => unsafe { silu_f32(x) },
            _ => x,
        }
    }

    #[inline(always)]
    pub unsafe fn div_u32(a: u32, b: u32) -> u32 {
        let q: u32;
        unsafe {
            asm!(
                "div.u32 {q}, {a}, {b};",
                q = out(reg32) q,
                a = in(reg32) a,
                b = in(reg32) b,
                options(nostack, nomem)
            );
        }
        q
    }

    #[inline(always)]
    pub unsafe fn rem_u32(a: u32, b: u32) -> u32 {
        let r: u32;
        unsafe {
            asm!(
                "rem.u32 {r}, {a}, {b};",
                r = out(reg32) r,
                a = in(reg32) a,
                b = in(reg32) b,
                options(nostack, nomem)
            );
        }
        r
    }

    /// Butterfly warp shuffle (`32` lanes) using `shfl.sync.bfly.b32` (PTX 6.5+).
    #[inline(always)]
    pub unsafe fn warp_shfl_xor_f32(val: f32, lane_mask: u32) -> f32 {
        let out_bits: u32;
        unsafe {
            asm!(
                "shfl.sync.bfly.b32 {d}, {s}, {m}, 0x1f, 0xffffffff;",
                d = out(reg32) out_bits,
                s = in(reg32) val.to_bits(),
                m = in(reg32) lane_mask,
                options(nostack, nomem)
            );
        }
        f32::from_bits(out_bits)
    }

    /// Indexed warp broadcast (`shfl.sync.idx.b32`) reading `val` from `src_lane` (`0..31`).
    #[inline(always)]
    pub unsafe fn warp_shfl_idx_f32(val: f32, src_lane: u32) -> f32 {
        let out_bits: u32;
        unsafe {
            asm!(
                "shfl.sync.idx.b32 {d}, {s}, {l}, 0x1f, 0xffffffff;",
                d = out(reg32) out_bits,
                s = in(reg32) val.to_bits(),
                l = in(reg32) src_lane,
                options(nostack, nomem)
            );
        }
        f32::from_bits(out_bits)
    }

    #[inline(always)]
    pub unsafe fn warp_shfl_xor_u32(val: u32, lane_mask: u32) -> u32 {
        let out_val: u32;
        unsafe {
            asm!(
                "shfl.sync.bfly.b32 {d}, {s}, {m}, 0x1f, 0xffffffff;",
                d = out(reg32) out_val,
                s = in(reg32) val,
                m = in(reg32) lane_mask,
                options(nostack, nomem)
            );
        }
        out_val
    }

    #[inline(always)]
    pub unsafe fn warp_allreduce_sum_f32(mut val: f32) -> f32 {
        unsafe {
            val += warp_shfl_xor_f32(val, 16);
            val += warp_shfl_xor_f32(val, 8);
            val += warp_shfl_xor_f32(val, 4);
            val += warp_shfl_xor_f32(val, 2);
            val += warp_shfl_xor_f32(val, 1);
        }
        val
    }

    /// Warp-wide deterministic argmax reduction (`(score, index)` -> largest score, smallest index on tie).
    #[inline(always)]
    pub unsafe fn warp_allreduce_argmax(mut score: f32, mut idx: u32) -> (f32, u32) {
        let mut mask = 16u32;
        while mask >= 1 {
            let o_score = unsafe { warp_shfl_xor_f32(score, mask) };
            let o_idx = unsafe { warp_shfl_xor_u32(idx, mask) };
            if o_score > score || (o_score == score && o_idx < idx) {
                score = o_score;
                idx = o_idx;
            }
            mask >>= 1;
        }
        (score, idx)
    }
}

// ============================================================================
// Kernel 1: Minimal Zero-CUDA Closed-Loop PoC (`out[i] = alpha * a[i] + b[i]`)
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn saxpy_fma_kernel(params: SaxpyFmaParams) {
    let idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    if idx < params.n {
        let byte_off = (idx as u64) * 4;
        let a = unsafe { ptx::ldg_f32(params.a_va + byte_off) };
        let b = unsafe { ptx::ldg_f32(params.b_va + byte_off) };
        let res = unsafe { ptx::fma_f32(a, params.alpha, b) };
        unsafe { ptx::stg_f32(params.out_va + byte_off, res) };
    }
}

// ============================================================================
// Kernel 2: NV12 DMA-BUF Bilinear Resize + BT.601 YUV->RGB + ImageNet Norm
//           + ViT/DINOv2 Patch Linear Projection + Positional Embedding
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn nv12_patch_embed_kernel(params: Nv12PatchEmbedParams) {
    let global_idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    let num_patches = params.dst_grid_w * params.dst_grid_h;
    let total_elems = num_patches * params.d_model;
    if global_idx >= total_elems || params.d_model == 0 || params.dst_grid_w == 0 {
        return;
    }

    let patch_idx = unsafe { ptx::div_u32(global_idx, params.d_model) };
    let ch_out = unsafe { ptx::rem_u32(global_idx, params.d_model) };
    let patch_y = unsafe { ptx::div_u32(patch_idx, params.dst_grid_w) };
    let patch_x = unsafe { ptx::rem_u32(patch_idx, params.dst_grid_w) };

    let dst_w = params.dst_grid_w * params.patch_size;
    let dst_h = params.dst_grid_h * params.patch_size;
    let inv_dst_w = unsafe { ptx::rcp_f32(dst_w as f32) };
    let inv_dst_h = unsafe { ptx::rcp_f32(dst_h as f32) };
    let inv_255 = 1.0 / 255.0;

    const MEAN_R: f32 = 0.485;
    const MEAN_G: f32 = 0.456;
    const MEAN_B: f32 = 0.406;
    const INV_STD_R: f32 = 4.3668122;
    const INV_STD_G: f32 = 4.4642857;
    const INV_STD_B: f32 = 4.4444444;

    let patch_area = params.patch_size * params.patch_size;
    let weight_row_base = params.proj_weight_va + ((ch_out * 3 * patch_area) as u64) * 4;

    let mut acc = if params.proj_bias_va != 0 {
        unsafe { ptx::ldg_f32(params.proj_bias_va + (ch_out as u64) * 4) }
    } else {
        0.0
    };

    let max_sy = (params.src_h - 1) as f32;
    let max_sx = (params.src_w - 1) as f32;

    let mut py = 0u32;
    while py < params.patch_size {
        let dy = patch_y * params.patch_size + py;
        let fy = (((dy as f32) + 0.5) * (params.src_h as f32) * inv_dst_h - 0.5).clamp(0.0, max_sy);
        let y0 = fy as u32;
        let y1 = if y0 + 1 < params.src_h { y0 + 1 } else { y0 };
        let ly = fy - (y0 as f32);
        let hy = 1.0 - ly;
        let uvy = y0 >> 1;

        let mut px = 0u32;
        while px < params.patch_size {
            let dx = patch_x * params.patch_size + px;
            let fx =
                (((dx as f32) + 0.5) * (params.src_w as f32) * inv_dst_w - 0.5).clamp(0.0, max_sx);
            let x0 = fx as u32;
            let x1 = if x0 + 1 < params.src_w { x0 + 1 } else { x0 };
            let lx = fx - (x0 as f32);
            let hx = 1.0 - lx;
            let uvx = x0 & !1u32;

            let y00 =
                unsafe { ptx::ldg_u8(params.y_plane_va + (y0 * params.y_stride + x0) as u64) as f32 };
            let y01 =
                unsafe { ptx::ldg_u8(params.y_plane_va + (y0 * params.y_stride + x1) as u64) as f32 };
            let y10 =
                unsafe { ptx::ldg_u8(params.y_plane_va + (y1 * params.y_stride + x0) as u64) as f32 };
            let y11 =
                unsafe { ptx::ldg_u8(params.y_plane_va + (y1 * params.y_stride + x1) as u64) as f32 };
            let y_val = (y00 * hx + y01 * lx) * hy + (y10 * hx + y11 * lx) * ly;

            let uv_addr = params.uv_plane_va + (uvy * params.uv_stride + uvx) as u64;
            let u_val = unsafe { ptx::ldg_u8(uv_addr) as f32 } - 128.0;
            let v_val = unsafe { ptx::ldg_u8(uv_addr + 1) as f32 } - 128.0;

            let r_raw = unsafe { ptx::fma_f32(1.402, v_val, y_val) } * inv_255;
            let g_tmp = unsafe { ptx::fma_f32(-0.344136, u_val, y_val) };
            let g_raw = unsafe { ptx::fma_f32(-0.714136, v_val, g_tmp) } * inv_255;
            let b_raw = unsafe { ptx::fma_f32(1.772, u_val, y_val) } * inv_255;

            let nr = (r_raw.clamp(0.0, 1.0) - MEAN_R) * INV_STD_R;
            let ng = (g_raw.clamp(0.0, 1.0) - MEAN_G) * INV_STD_G;
            let nb = (b_raw.clamp(0.0, 1.0) - MEAN_B) * INV_STD_B;

            let p_off = py * params.patch_size + px;
            let wr = unsafe { ptx::ldg_f32(weight_row_base + (p_off as u64) * 4) };
            let wg = unsafe { ptx::ldg_f32(weight_row_base + ((patch_area + p_off) as u64) * 4) };
            let wb =
                unsafe { ptx::ldg_f32(weight_row_base + ((2 * patch_area + p_off) as u64) * 4) };

            acc = unsafe { ptx::fma_f32(nr, wr, acc) };
            acc = unsafe { ptx::fma_f32(ng, wg, acc) };
            acc = unsafe { ptx::fma_f32(nb, wb, acc) };

            px += 1;
        }
        py += 1;
    }

    if params.pos_embed_va != 0 {
        acc += unsafe { ptx::ldg_f32(params.pos_embed_va + (global_idx as u64) * 4) };
    }
    unsafe { ptx::stg_f32(params.tokens_out_va + (global_idx as u64) * 4, acc) };
}

// ============================================================================
// Kernel 3: Static RGB Image Bilinear Resize (`align_corners=False`) + ImageNet
//           Normalization + Windowed `P x P` Patch-Im2Col (`[num_patches, 3*P*P]`)
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn rgb_resize_norm_im2col_kernel(params: RgbResizeIm2ColParams) {
    let pix_idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    let total_dst_pixels = params.dst_size * params.dst_size;
    if pix_idx >= total_dst_pixels || params.patch_size == 0 || params.num_windows == 0 {
        return;
    }

    let dy = unsafe { ptx::div_u32(pix_idx, params.dst_size) };
    let dx = unsafe { ptx::rem_u32(pix_idx, params.dst_size) };

    let gpy = unsafe { ptx::div_u32(dy, params.patch_size) };
    let py = unsafe { ptx::rem_u32(dy, params.patch_size) };
    let gpx = unsafe { ptx::div_u32(dx, params.patch_size) };
    let px = unsafe { ptx::rem_u32(dx, params.patch_size) };

    let grid = unsafe { ptx::div_u32(params.dst_size, params.patch_size) };
    let win_grid = unsafe { ptx::div_u32(grid, params.num_windows) };

    let wy = unsafe { ptx::div_u32(gpy, win_grid) };
    let lpy = unsafe { ptx::rem_u32(gpy, win_grid) };
    let wx = unsafe { ptx::div_u32(gpx, win_grid) };
    let lpx = unsafe { ptx::rem_u32(gpx, win_grid) };

    let w_idx = wy * params.num_windows + wx;
    let patches_per_win = win_grid * win_grid;
    let win_patch_row = w_idx * patches_per_win + (lpy * win_grid + lpx);

    let inv_dst = unsafe { ptx::rcp_f32(params.dst_size as f32) };
    let fy = ((dy as f32) + 0.5) * (params.src_h as f32) * inv_dst - 0.5;
    let fx = ((dx as f32) + 0.5) * (params.src_w as f32) * inv_dst - 0.5;

    let max_y = (params.src_h - 1) as f32;
    let max_x = (params.src_w - 1) as f32;
    let fy_c = fy.clamp(0.0, max_y);
    let fx_c = fx.clamp(0.0, max_x);

    let y0 = fy_c as u32;
    let y1 = if y0 + 1 < params.src_h { y0 + 1 } else { y0 };
    let x0 = fx_c as u32;
    let x1 = if x0 + 1 < params.src_w { x0 + 1 } else { x0 };

    let ly = fy_c - (y0 as f32);
    let hy = 1.0 - ly;
    let lx = fx_c - (x0 as f32);
    let hx = 1.0 - lx;

    let w00 = hy * hx;
    let w01 = hy * lx;
    let w10 = ly * hx;
    let w11 = ly * lx;

    let off00 = ((y0 * params.src_w + x0) * 3) as u64;
    let off01 = ((y0 * params.src_w + x1) * 3) as u64;
    let off10 = ((y1 * params.src_w + x0) * 3) as u64;
    let off11 = ((y1 * params.src_w + x1) * 3) as u64;

    const INV_255: f32 = 1.0 / 255.0;
    const MEAN_R: f32 = 0.485;
    const MEAN_G: f32 = 0.456;
    const MEAN_B: f32 = 0.406;
    const INV_STD_R: f32 = 1.0 / 0.229;
    const INV_STD_G: f32 = 1.0 / 0.224;
    const INV_STD_B: f32 = 1.0 / 0.225;

    let r00 = unsafe { ptx::ldg_u8(params.rgb_va + off00) as f32 };
    let r01 = unsafe { ptx::ldg_u8(params.rgb_va + off01) as f32 };
    let r10 = unsafe { ptx::ldg_u8(params.rgb_va + off10) as f32 };
    let r11 = unsafe { ptx::ldg_u8(params.rgb_va + off11) as f32 };
    let r = (r00 * w00 + r01 * w01 + r10 * w10 + r11 * w11) * INV_255;

    let g00 = unsafe { ptx::ldg_u8(params.rgb_va + off00 + 1) as f32 };
    let g01 = unsafe { ptx::ldg_u8(params.rgb_va + off01 + 1) as f32 };
    let g10 = unsafe { ptx::ldg_u8(params.rgb_va + off10 + 1) as f32 };
    let g11 = unsafe { ptx::ldg_u8(params.rgb_va + off11 + 1) as f32 };
    let g = (g00 * w00 + g01 * w01 + g10 * w10 + g11 * w11) * INV_255;

    let b00 = unsafe { ptx::ldg_u8(params.rgb_va + off00 + 2) as f32 };
    let b01 = unsafe { ptx::ldg_u8(params.rgb_va + off01 + 2) as f32 };
    let b10 = unsafe { ptx::ldg_u8(params.rgb_va + off10 + 2) as f32 };
    let b11 = unsafe { ptx::ldg_u8(params.rgb_va + off11 + 2) as f32 };
    let b = (b00 * w00 + b01 * w01 + b10 * w10 + b11 * w11) * INV_255;

    let nr = (r - MEAN_R) * INV_STD_R;
    let ng = (g - MEAN_G) * INV_STD_G;
    let nb = (b - MEAN_B) * INV_STD_B;

    let patch_area = params.patch_size * params.patch_size;
    let k_stride = 3 * patch_area;
    let p_off = py * params.patch_size + px;
    let row_base = params.im2col_out_va + ((win_patch_row * k_stride) as u64) * 4;

    unsafe {
        ptx::stg_f32(row_base + (p_off as u64) * 4, nr);
        ptx::stg_f32(row_base + ((patch_area + p_off) as u64) * 4, ng);
        ptx::stg_f32(row_base + ((2 * patch_area + p_off) as u64) * 4, nb);
    }
}

// ============================================================================
// Kernel 4: Assemble Windowed DINOv2 Stem Tokens (`[W^2, 1 + P_win, d_model]`)
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dinov2_embed_win_assemble_kernel(params: EmbedWinAssembleParams) {
    let idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    let num_win_sq = params.num_windows * params.num_windows;
    let win_h = unsafe { ptx::div_u32(params.grid_h, params.num_windows) };
    let win_w = unsafe { ptx::div_u32(params.grid_w, params.num_windows) };
    let patches_per_win = win_h * win_w;
    let toks_per_win = 1 + patches_per_win;
    let total = num_win_sq * toks_per_win * params.d_model;
    if idx >= total || params.d_model == 0 {
        return;
    }

    let tok_global = unsafe { ptx::div_u32(idx, params.d_model) };
    let c = unsafe { ptx::rem_u32(idx, params.d_model) };
    let w_idx = unsafe { ptx::div_u32(tok_global, toks_per_win) };
    let t_in_win = unsafe { ptx::rem_u32(tok_global, toks_per_win) };

    let val = if t_in_win == 0 {
        let cls = unsafe { ptx::ldg_f32(params.cls_token_va + (c as u64) * 4) };
        let pos0 = unsafe { ptx::ldg_f32(params.pos_embed_va + (c as u64) * 4) };
        cls + pos0
    } else {
        let lp = t_in_win - 1;
        let wy = unsafe { ptx::div_u32(w_idx, params.num_windows) };
        let wx = unsafe { ptx::rem_u32(w_idx, params.num_windows) };
        let lpy = unsafe { ptx::div_u32(lp, win_w) };
        let lpx = unsafe { ptx::rem_u32(lp, win_w) };
        let gpy = wy * win_h + lpy;
        let gpx = wx * win_w + lpx;

        let win_patch = w_idx * patches_per_win + lp;
        let orig_patch = gpy * params.grid_w + gpx;

        let proj =
            unsafe { ptx::ldg_f32(params.patch_tokens_va + ((win_patch * params.d_model + c) as u64) * 4) };
        let pos = unsafe {
            ptx::ldg_f32(params.pos_embed_va + (((1 + orig_patch) * params.d_model + c) as u64) * 4)
        };
        proj + pos
    };

    unsafe { ptx::stg_f32(params.out_tokens_va + (idx as u64) * 4, val) };
}

// ============================================================================
// Kernel 5: DINOv2 Stage Unwindow + Final LayerNorm + 4-Stage Channel Concat
//           (blockDim.x = 32, gridDim.x = grid_h * grid_w)
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dinov2_stage_unwindow_ln_cat_kernel(
    params: StageUnwindowLnCatParams,
) {
    let orig_patch = unsafe { ptx::ctaid_x() };
    let lane = unsafe { ptx::tid_x() };
    let total_patches = params.grid_h * params.grid_w;
    if orig_patch >= total_patches || lane >= 32 || params.d_model == 0 {
        return;
    }

    let gpy = unsafe { ptx::div_u32(orig_patch, params.grid_w) };
    let gpx = unsafe { ptx::rem_u32(orig_patch, params.grid_w) };
    let win_h = unsafe { ptx::div_u32(params.grid_h, params.num_windows) };
    let win_w = unsafe { ptx::div_u32(params.grid_w, params.num_windows) };

    let wy = unsafe { ptx::div_u32(gpy, win_h) };
    let lpy = unsafe { ptx::rem_u32(gpy, win_h) };
    let wx = unsafe { ptx::div_u32(gpx, win_w) };
    let lpx = unsafe { ptx::rem_u32(gpx, win_w) };

    let w_idx = wy * params.num_windows + wx;
    let toks_per_win = 1 + win_h * win_w;
    let win_tok_idx = w_idx * toks_per_win + 1 + (lpy * win_w + lpx);

    let in_row = params.win_tokens_va + ((win_tok_idx * params.d_model) as u64) * 4;
    let out_row =
        params.dst_va + ((orig_patch * params.dst_stride + params.dst_col_offset) as u64) * 4;

    let mut local_sum = 0.0f32;
    let mut c = lane;
    while c < params.d_model {
        local_sum += unsafe { ptx::ldg_f32(in_row + (c as u64) * 4) };
        c += 32;
    }
    let inv_d = unsafe { ptx::rcp_f32(params.d_model as f32) };
    let mean = unsafe { ptx::warp_allreduce_sum_f32(local_sum) } * inv_d;

    let mut local_var = 0.0f32;
    c = lane;
    while c < params.d_model {
        let diff = unsafe { ptx::ldg_f32(in_row + (c as u64) * 4) } - mean;
        local_var = unsafe { ptx::fma_f32(diff, diff, local_var) };
        c += 32;
    }
    let var = unsafe { ptx::warp_allreduce_sum_f32(local_var) } * inv_d;
    let inv_std = unsafe { ptx::rsqrt_f32(var + params.eps) };

    c = lane;
    while c < params.d_model {
        let byte_c = (c as u64) * 4;
        let x = unsafe { ptx::ldg_f32(in_row + byte_c) };
        let gamma = unsafe { ptx::ldg_f32(params.gamma_va + byte_c) };
        let beta = unsafe { ptx::ldg_f32(params.beta_va + byte_c) };
        let y = unsafe { ptx::fma_f32((x - mean) * inv_std, gamma, beta) };
        unsafe { ptx::stg_f32(out_row + byte_c, y) };
        c += 32;
    }
}

// ============================================================================
// Kernel 6: Warp-Shuffle LayerNorm (+ Optional Activation & Strided Output)
//           (blockDim.x = 32, gridDim.x = num_tokens)
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dinov2_layernorm_kernel(params: DinoV2LayerNormParams) {
    let token_idx = unsafe { ptx::ctaid_x() };
    let lane = unsafe { ptx::tid_x() };
    if token_idx >= params.num_tokens || lane >= 32 || params.d_model == 0 {
        return;
    }

    let in_s = if params.in_stride != 0 {
        params.in_stride
    } else {
        params.d_model
    };
    let out_s = if params.out_stride != 0 {
        params.out_stride
    } else {
        params.d_model
    };

    let in_row = params.input_va + ((token_idx * in_s) as u64) * 4;
    let out_row = params.output_va + ((token_idx * out_s) as u64) * 4;

    let mut local_sum = 0.0f32;
    let mut c = lane;
    while c < params.d_model {
        local_sum += unsafe { ptx::ldg_f32(in_row + (c as u64) * 4) };
        c += 32;
    }
    let inv_d = unsafe { ptx::rcp_f32(params.d_model as f32) };
    let mean = unsafe { ptx::warp_allreduce_sum_f32(local_sum) } * inv_d;

    let mut local_var = 0.0f32;
    c = lane;
    while c < params.d_model {
        let diff = unsafe { ptx::ldg_f32(in_row + (c as u64) * 4) } - mean;
        local_var = unsafe { ptx::fma_f32(diff, diff, local_var) };
        c += 32;
    }
    let var = unsafe { ptx::warp_allreduce_sum_f32(local_var) } * inv_d;
    let inv_std = unsafe { ptx::rsqrt_f32(var + params.eps) };

    c = lane;
    while c < params.d_model {
        let byte_c = (c as u64) * 4;
        let x = unsafe { ptx::ldg_f32(in_row + byte_c) };
        let gamma = unsafe { ptx::ldg_f32(params.gamma_va + byte_c) };
        let beta = unsafe { ptx::ldg_f32(params.beta_va + byte_c) };
        let norm = (x - mean) * inv_std;
        let y = unsafe { ptx::fma_f32(norm, gamma, beta) };
        let out_v = unsafe { ptx::apply_act(y, params.act_mode) };
        unsafe { ptx::stg_f32(out_row + byte_c, out_v) };
        c += 32;
    }
}

// ============================================================================
// Kernel 7: Shared-Memory 64x64 Tiled Dense GEMM (`C = act(A * B^T + bias) + res`)
//           Fast path: `blockDim = (16, 16)` (256 threads, 4x4 register tile/thread, K_TILE=16).
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dinov2_gemm_f32_kernel(params: DinoV2GemmParams) {
    let bx = unsafe { ptx::ntid_x() };
    let by = unsafe { ptx::ntid_y() };
    let c_stride = if params.c_stride != 0 {
        params.c_stride
    } else {
        params.n
    };

    if bx == 8 && by == 16 && params.b_packed_f16 != 0 {
        // Double-buffered `HFMA2` (`fma.rn.f16x2`, 471.9 GFLOPS peak on GM20B `sm_53`) `BM=64 x BN=64 x BK=16`
        // (`128` threads/CTA, `4x8 = 32` outputs/thread, `K_SEG=64` segmented FP32 master accumulation).
        let tx = unsafe { ptx::tid_x() }; // 0..7
        let ty = unsafe { ptx::tid_y() }; // 0..15
        let tid = ty * 8 + tx; // 0..127

        let tile_m_base = unsafe { ptx::ctaid_y() } * 64;
        let tile_n_base = unsafe { ptx::ctaid_x() } * 64;
        let k_tiles = (params.k + 15) >> 4;
        if k_tiles == 0 {
            return;
        }

        let b_nt_base = params.b_va + ((unsafe { ptx::ctaid_x() } * k_tiles) as u64) * 2048;
        let b_smem_thread_off = ((tid >> 3) * 144) + ((tid & 7) * 16);

        let a_row_local = tid >> 1; // 0..63
        let a_k_half = (tid & 1) * 8; // 0 or 8
        let a_global_row = tile_m_base + a_row_local;
        let a_row_valid = a_global_row < params.m;
        let a_row_base = params.a_va + ((a_global_row * params.k) as u64) * 4;
        let can_vec8_a = (params.k & 15) == 0 && (params.a_va & 15) == 0;
        let a_smem_base_off = (a_k_half * 144) + (a_row_local * 2);

        macro_rules! fetch_a8 {
            ($kt:expr) => {{
                let gk = ($kt * 16) + a_k_half;
                if can_vec8_a {
                    if a_row_valid {
                        let ptr = a_row_base + (gk as u64) * 4;
                        let v0 = unsafe { ptx::ldg_v4_f32(ptr) };
                        let v1 = unsafe { ptx::ldg_v4_f32(ptr + 16) };
                        (v0.0, v0.1, v0.2, v0.3, v1.0, v1.1, v1.2, v1.3)
                    } else {
                        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                    }
                } else {
                    let ld1 = |off: u32| -> f32 {
                        let kk = gk + off;
                        if a_row_valid && kk < params.k {
                            unsafe { ptx::ldg_f32(a_row_base + (kk as u64) * 4) }
                        } else {
                            0.0
                        }
                    };
                    (ld1(0), ld1(1), ld1(2), ld1(3), ld1(4), ld1(5), ld1(6), ld1(7))
                }
            }};
        }

        macro_rules! store_a8_smem {
            ($buf_off:expr, $av:expr) => {{
                let base = $buf_off + a_smem_base_off;
                unsafe {
                    ptx::smem_a_store_f16_from_f32(base, $av.0);
                    ptx::smem_a_store_f16_from_f32(base + 144, $av.1);
                    ptx::smem_a_store_f16_from_f32(base + 288, $av.2);
                    ptx::smem_a_store_f16_from_f32(base + 432, $av.3);
                    ptx::smem_a_store_f16_from_f32(base + 576, $av.4);
                    ptx::smem_a_store_f16_from_f32(base + 720, $av.5);
                    ptx::smem_a_store_f16_from_f32(base + 864, $av.6);
                    ptx::smem_a_store_f16_from_f32(base + 1008, $av.7);
                }
            }};
        }

        // Prologue: stage Tile 0 into buffer 0
        {
            let bv0 = unsafe { ptx::ldg_v4_u32(b_nt_base + (tid as u64) * 16) };
            let av0 = fetch_a8!(0u32);
            unsafe { ptx::smem_b_store_v4_u32(b_smem_thread_off, bv0) };
            store_a8_smem!(0u32, av0);
            unsafe { ptx::bar_sync_0() };
        }

        // 32 FP32 master accumulators (`4 rows x 8 cols`) + 16 `f16x2` segment accumulators
        let (mut f00, mut f01, mut f02, mut f03, mut f04, mut f05, mut f06, mut f07) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut f10, mut f11, mut f12, mut f13, mut f14, mut f15, mut f16, mut f17) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut f20, mut f21, mut f22, mut f23, mut f24, mut f25, mut f26, mut f27) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut f30, mut f31, mut f32_, mut f33, mut f34, mut f35, mut f36, mut f37) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let (mut h00, mut h01, mut h02, mut h03) = (0u32, 0u32, 0u32, 0u32);
        let (mut h10, mut h11, mut h12, mut h13) = (0u32, 0u32, 0u32, 0u32);
        let (mut h20, mut h21, mut h22, mut h23) = (0u32, 0u32, 0u32, 0u32);
        let (mut h30, mut h31, mut h32, mut h33) = (0u32, 0u32, 0u32, 0u32);

        let m_smem_col = ty * 8;
        let n_smem_col = tx * 16;
        let mut buf: u32 = 0;
        let mut kt: u32 = 0;

        while kt < k_tiles {
            let has_next = (kt + 1) < k_tiles;
            let (nb, na) = if has_next {
                let next_b = unsafe {
                    ptx::ldg_v4_u32(b_nt_base + ((kt + 1) as u64) * 2048 + (tid as u64) * 16)
                };
                let next_a = fetch_a8!(kt + 1);
                (next_b, next_a)
            } else {
                ((0, 0, 0, 0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            };

            let cur_off = buf * 2304;
            macro_rules! hfma_step {
                ($t:expr) => {{
                    let a_off = cur_off + ($t * 144) + m_smem_col;
                    let b_off = cur_off + ($t * 144) + n_smem_col;
                    let (a01, a23) = unsafe { ptx::smem_a_load_v2_u32(a_off) };
                    let (b01, b23, b45, b67) = unsafe { ptx::smem_b_load_v4_u32(b_off) };
                    unsafe {
                        ptx::hfma2_2x4(
                            a01, b01, b23, b45, b67, &mut h00, &mut h01, &mut h02, &mut h03,
                            &mut h10, &mut h11, &mut h12, &mut h13,
                        );
                        ptx::hfma2_2x4(
                            a23, b01, b23, b45, b67, &mut h20, &mut h21, &mut h22, &mut h23,
                            &mut h30, &mut h31, &mut h32, &mut h33,
                        );
                    }
                }};
            }

            hfma_step!(0);
            hfma_step!(1);
            hfma_step!(2);
            hfma_step!(3);
            hfma_step!(4);
            hfma_step!(5);
            hfma_step!(6);
            hfma_step!(7);
            hfma_step!(8);
            hfma_step!(9);
            hfma_step!(10);
            hfma_step!(11);
            hfma_step!(12);
            hfma_step!(13);
            hfma_step!(14);
            hfma_step!(15);

            // Segmented FP32 flush every 4 tiles (`K_SEG = 64`) or on the final tile
            if ((kt & 3) == 3) || !has_next {
                macro_rules! flush_pair {
                    ($h:ident, $fa:ident, $fb:ident) => {{
                        let (lo, hi) = unsafe { ptx::unpack_f16x2_to_f32x2($h) };
                        $fa += lo;
                        $fb += hi;
                        $h = 0;
                    }};
                }
                flush_pair!(h00, f00, f01);
                flush_pair!(h01, f02, f03);
                flush_pair!(h02, f04, f05);
                flush_pair!(h03, f06, f07);
                flush_pair!(h10, f10, f11);
                flush_pair!(h11, f12, f13);
                flush_pair!(h12, f14, f15);
                flush_pair!(h13, f16, f17);
                flush_pair!(h20, f20, f21);
                flush_pair!(h21, f22, f23);
                flush_pair!(h22, f24, f25);
                flush_pair!(h23, f26, f27);
                flush_pair!(h30, f30, f31);
                flush_pair!(h31, f32_, f33);
                flush_pair!(h32, f34, f35);
                flush_pair!(h33, f36, f37);
            }

            if has_next {
                let next_buf = buf ^ 1;
                let next_off = next_buf * 2304;
                unsafe { ptx::smem_b_store_v4_u32(next_off + b_smem_thread_off, nb) };
                store_a8_smem!(next_off, na);
                buf = next_buf;
                unsafe { ptx::bar_sync_0() };
            }
            kt += 1;
        }

        let row_base = tile_m_base + ty * 4;
        let col_base = tile_n_base + tx * 8;
        let ld_bias = |c_off: u32| -> f32 {
            let gc = col_base + c_off;
            if params.bias_va != 0 && gc < params.n {
                unsafe { ptx::ldg_f32(params.bias_va + (gc as u64) * 4) }
            } else {
                0.0
            }
        };
        let (b0, b1, b2, b3, b4, b5, b6, b7) = (
            ld_bias(0),
            ld_bias(1),
            ld_bias(2),
            ld_bias(3),
            ld_bias(4),
            ld_bias(5),
            ld_bias(6),
            ld_bias(7),
        );

        let can_vec_out = col_base + 7 < params.n
            && (c_stride & 3) == 0
            && (params.c_va & 15) == 0
            && (params.residual_va == 0
                || ((params.n & 3) == 0 && (params.residual_va & 15) == 0));

        if can_vec_out {
            macro_rules! store_row_v8 {
                ($r_off:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr, $a4:expr, $a5:expr, $a6:expr, $a7:expr) => {{
                    let row = row_base + $r_off;
                    if row < params.m {
                        let mut v0 = unsafe { ptx::apply_act($a0 + b0, params.act_mode) };
                        let mut v1 = unsafe { ptx::apply_act($a1 + b1, params.act_mode) };
                        let mut v2 = unsafe { ptx::apply_act($a2 + b2, params.act_mode) };
                        let mut v3 = unsafe { ptx::apply_act($a3 + b3, params.act_mode) };
                        let mut v4 = unsafe { ptx::apply_act($a4 + b4, params.act_mode) };
                        let mut v5 = unsafe { ptx::apply_act($a5 + b5, params.act_mode) };
                        let mut v6 = unsafe { ptx::apply_act($a6 + b6, params.act_mode) };
                        let mut v7 = unsafe { ptx::apply_act($a7 + b7, params.act_mode) };
                        if params.residual_va != 0 {
                            let r_ptr = params.residual_va + ((row * params.n + col_base) as u64) * 4;
                            let r_lo = unsafe { ptx::ldg_v4_f32(r_ptr) };
                            let r_hi = unsafe { ptx::ldg_v4_f32(r_ptr + 16) };
                            v0 += r_lo.0;
                            v1 += r_lo.1;
                            v2 += r_lo.2;
                            v3 += r_lo.3;
                            v4 += r_hi.0;
                            v5 += r_hi.1;
                            v6 += r_hi.2;
                            v7 += r_hi.3;
                        }
                        let c_ptr = params.c_va + ((row * c_stride + col_base) as u64) * 4;
                        unsafe {
                            ptx::stg_v4_f32(c_ptr, (v0, v1, v2, v3));
                            ptx::stg_v4_f32(c_ptr + 16, (v4, v5, v6, v7));
                        }
                    }
                }};
            }
            store_row_v8!(0, f00, f01, f02, f03, f04, f05, f06, f07);
            store_row_v8!(1, f10, f11, f12, f13, f14, f15, f16, f17);
            store_row_v8!(2, f20, f21, f22, f23, f24, f25, f26, f27);
            store_row_v8!(3, f30, f31, f32_, f33, f34, f35, f36, f37);
            return;
        }

        macro_rules! store_cell8 {
            ($r_off:expr, $c_off:expr, $acc:expr, $bias:expr) => {{
                let row = row_base + $r_off;
                let col = col_base + $c_off;
                if row < params.m && col < params.n {
                    let mut v = unsafe { ptx::apply_act($acc + $bias, params.act_mode) };
                    if params.residual_va != 0 {
                        v += unsafe {
                            ptx::ldg_f32(params.residual_va + ((row * params.n + col) as u64) * 4)
                        };
                    }
                    unsafe { ptx::stg_f32(params.c_va + ((row * c_stride + col) as u64) * 4, v) };
                }
            }};
        }
        macro_rules! store_row_scalar8 {
            ($r_off:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr, $a4:expr, $a5:expr, $a6:expr, $a7:expr) => {{
                store_cell8!($r_off, 0, $a0, b0);
                store_cell8!($r_off, 1, $a1, b1);
                store_cell8!($r_off, 2, $a2, b2);
                store_cell8!($r_off, 3, $a3, b3);
                store_cell8!($r_off, 4, $a4, b4);
                store_cell8!($r_off, 5, $a5, b5);
                store_cell8!($r_off, 6, $a6, b6);
                store_cell8!($r_off, 7, $a7, b7);
            }};
        }
        store_row_scalar8!(0, f00, f01, f02, f03, f04, f05, f06, f07);
        store_row_scalar8!(1, f10, f11, f12, f13, f14, f15, f16, f17);
        store_row_scalar8!(2, f20, f21, f22, f23, f24, f25, f26, f27);
        store_row_scalar8!(3, f30, f31, f32_, f33, f34, f35, f36, f37);
        return;
    }

    if bx == 16 && by == 16 {
        let tx = unsafe { ptx::tid_x() }; // 0..15
        let ty = unsafe { ptx::tid_y() }; // 0..15
        let tid = ty * 16 + tx; // 0..255

        // High-occupancy `BM=64 x BN=64 x BK=16` (`4x4 = 16` FP32 accumulators/thread, 56 regs -> 4 CTAs/SM):
        let tile_m_base = unsafe { ptx::ctaid_y() } * 64;
        let tile_n_base = unsafe { ptx::ctaid_x() } * 64;

        let load_row = tid >> 2; // 0..63
        let load_k_off = (tid & 3) * 4; // 0, 4, 8, 12

        let a_global_row = tile_m_base + load_row;
        let b_global_row = tile_n_base + load_row;
        let can_vec4 = (params.k & 3) == 0 && ((params.a_va | params.b_va) & 15) == 0;

        let mut acc00 = 0.0f32;
        let mut acc01 = 0.0f32;
        let mut acc02 = 0.0f32;
        let mut acc03 = 0.0f32;
        let mut acc10 = 0.0f32;
        let mut acc11 = 0.0f32;
        let mut acc12 = 0.0f32;
        let mut acc13 = 0.0f32;
        let mut acc20 = 0.0f32;
        let mut acc21 = 0.0f32;
        let mut acc22 = 0.0f32;
        let mut acc23 = 0.0f32;
        let mut acc30 = 0.0f32;
        let mut acc31 = 0.0f32;
        let mut acc32 = 0.0f32;
        let mut acc33 = 0.0f32;

        let m_byte_off = ty * 16;
        let n_byte_off = tx * 16;

        let mut k_tile = 0u32;
        while k_tile < params.k {
            let gk = k_tile + load_k_off;

            if can_vec4 {
                let (a0, a1, a2, a3) = if a_global_row < params.m && gk < params.k {
                    unsafe {
                        ptx::ldg_v4_f32(params.a_va + ((a_global_row * params.k + gk) as u64) * 4)
                    }
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };
                let (b0, b1, b2, b3) = if b_global_row < params.n && gk < params.k {
                    unsafe {
                        ptx::ldg_v4_f32(params.b_va + ((b_global_row * params.k + gk) as u64) * 4)
                    }
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };
                let k_smem0 = (load_k_off * 68 + load_row) * 4;
                unsafe {
                    ptx::smem_a_store_f32(k_smem0, a0);
                    ptx::smem_a_store_f32(k_smem0 + 272, a1);
                    ptx::smem_a_store_f32(k_smem0 + 544, a2);
                    ptx::smem_a_store_f32(k_smem0 + 816, a3);
                    ptx::smem_b_store_f32(k_smem0, b0);
                    ptx::smem_b_store_f32(k_smem0 + 272, b1);
                    ptx::smem_b_store_f32(k_smem0 + 544, b2);
                    ptx::smem_b_store_f32(k_smem0 + 816, b3);
                }
            } else {
                let mut j = 0u32;
                while j < 4 {
                    let kk = gk + j;
                    let a_val = if a_global_row < params.m && kk < params.k {
                        unsafe {
                            ptx::ldg_f32(params.a_va + ((a_global_row * params.k + kk) as u64) * 4)
                        }
                    } else {
                        0.0
                    };
                    let b_val = if b_global_row < params.n && kk < params.k {
                        unsafe {
                            ptx::ldg_f32(params.b_va + ((b_global_row * params.k + kk) as u64) * 4)
                        }
                    } else {
                        0.0
                    };
                    let dst_off = ((load_k_off + j) * 68 + load_row) * 4;
                    unsafe {
                        ptx::smem_a_store_f32(dst_off, a_val);
                        ptx::smem_b_store_f32(dst_off, b_val);
                    }
                    j += 1;
                }
            }

            unsafe { ptx::bar_sync_0() };

            macro_rules! gemm_step {
                ($t:expr) => {{
                    let row_off: u32 = ($t * 272) + m_byte_off;
                    let col_off: u32 = ($t * 272) + n_byte_off;
                    let (a0, a1, a2, a3) = unsafe { ptx::smem_a_load_v4(row_off) };
                    let (b0, b1, b2, b3) = unsafe { ptx::smem_b_load_v4(col_off) };
                    acc00 = unsafe { ptx::fma_f32(a0, b0, acc00) };
                    acc01 = unsafe { ptx::fma_f32(a0, b1, acc01) };
                    acc02 = unsafe { ptx::fma_f32(a0, b2, acc02) };
                    acc03 = unsafe { ptx::fma_f32(a0, b3, acc03) };
                    acc10 = unsafe { ptx::fma_f32(a1, b0, acc10) };
                    acc11 = unsafe { ptx::fma_f32(a1, b1, acc11) };
                    acc12 = unsafe { ptx::fma_f32(a1, b2, acc12) };
                    acc13 = unsafe { ptx::fma_f32(a1, b3, acc13) };
                    acc20 = unsafe { ptx::fma_f32(a2, b0, acc20) };
                    acc21 = unsafe { ptx::fma_f32(a2, b1, acc21) };
                    acc22 = unsafe { ptx::fma_f32(a2, b2, acc22) };
                    acc23 = unsafe { ptx::fma_f32(a2, b3, acc23) };
                    acc30 = unsafe { ptx::fma_f32(a3, b0, acc30) };
                    acc31 = unsafe { ptx::fma_f32(a3, b1, acc31) };
                    acc32 = unsafe { ptx::fma_f32(a3, b2, acc32) };
                    acc33 = unsafe { ptx::fma_f32(a3, b3, acc33) };
                }};
            }

            gemm_step!(0);
            gemm_step!(1);
            gemm_step!(2);
            gemm_step!(3);
            gemm_step!(4);
            gemm_step!(5);
            gemm_step!(6);
            gemm_step!(7);
            gemm_step!(8);
            gemm_step!(9);
            gemm_step!(10);
            gemm_step!(11);
            gemm_step!(12);
            gemm_step!(13);
            gemm_step!(14);
            gemm_step!(15);

            unsafe { ptx::bar_sync_0() };
            k_tile += 16;
        }

        let row_base = tile_m_base + ty * 4;
        let col_base = tile_n_base + tx * 4;
        let bias0 = if params.bias_va != 0 && col_base < params.n {
            unsafe { ptx::ldg_f32(params.bias_va + (col_base as u64) * 4) }
        } else {
            0.0
        };
        let bias1 = if params.bias_va != 0 && col_base + 1 < params.n {
            unsafe { ptx::ldg_f32(params.bias_va + ((col_base + 1) as u64) * 4) }
        } else {
            0.0
        };
        let bias2 = if params.bias_va != 0 && col_base + 2 < params.n {
            unsafe { ptx::ldg_f32(params.bias_va + ((col_base + 2) as u64) * 4) }
        } else {
            0.0
        };
        let bias3 = if params.bias_va != 0 && col_base + 3 < params.n {
            unsafe { ptx::ldg_f32(params.bias_va + ((col_base + 3) as u64) * 4) }
        } else {
            0.0
        };

        let can_vec_out = col_base + 3 < params.n
            && (c_stride & 3) == 0
            && (params.c_va & 15) == 0
            && (params.residual_va == 0
                || ((params.n & 3) == 0 && (params.residual_va & 15) == 0));

        if can_vec_out {
            macro_rules! store_row_v4 {
                ($r_off:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                    let row = row_base + $r_off;
                    if row < params.m {
                        let mut v0 = unsafe { ptx::apply_act($a0 + bias0, params.act_mode) };
                        let mut v1 = unsafe { ptx::apply_act($a1 + bias1, params.act_mode) };
                        let mut v2 = unsafe { ptx::apply_act($a2 + bias2, params.act_mode) };
                        let mut v3 = unsafe { ptx::apply_act($a3 + bias3, params.act_mode) };
                        if params.residual_va != 0 {
                            let (r0, r1, r2, r3) = unsafe {
                                ptx::ldg_v4_f32(
                                    params.residual_va + ((row * params.n + col_base) as u64) * 4,
                                )
                            };
                            v0 += r0;
                            v1 += r1;
                            v2 += r2;
                            v3 += r3;
                        }
                        unsafe {
                            ptx::stg_v4_f32(
                                params.c_va + ((row * c_stride + col_base) as u64) * 4,
                                (v0, v1, v2, v3),
                            );
                        }
                    }
                }};
            }
            store_row_v4!(0, acc00, acc01, acc02, acc03);
            store_row_v4!(1, acc10, acc11, acc12, acc13);
            store_row_v4!(2, acc20, acc21, acc22, acc23);
            store_row_v4!(3, acc30, acc31, acc32, acc33);
            return;
        }

        macro_rules! store_cell {
            ($r_off:expr, $c_off:expr, $acc:expr, $bias:expr) => {{
                let row = row_base + $r_off;
                let col = col_base + $c_off;
                if row < params.m && col < params.n {
                    let mut v = unsafe { ptx::apply_act($acc + $bias, params.act_mode) };
                    if params.residual_va != 0 {
                        v += unsafe {
                            ptx::ldg_f32(params.residual_va + ((row * params.n + col) as u64) * 4)
                        };
                    }
                    unsafe {
                        ptx::stg_f32(params.c_va + ((row * c_stride + col) as u64) * 4, v);
                    }
                }
            }};
        }

        store_cell!(0, 0, acc00, bias0);
        store_cell!(0, 1, acc01, bias1);
        store_cell!(0, 2, acc02, bias2);
        store_cell!(0, 3, acc03, bias3);
        store_cell!(1, 0, acc10, bias0);
        store_cell!(1, 1, acc11, bias1);
        store_cell!(1, 2, acc12, bias2);
        store_cell!(1, 3, acc13, bias3);
        store_cell!(2, 0, acc20, bias0);
        store_cell!(2, 1, acc21, bias1);
        store_cell!(2, 2, acc22, bias2);
        store_cell!(2, 3, acc23, bias3);
        store_cell!(3, 0, acc30, bias0);
        store_cell!(3, 1, acc31, bias1);
        store_cell!(3, 2, acc32, bias2);
        store_cell!(3, 3, acc33, bias3);
        return;
    }

    // Fallback path for arbitrary blockDim
    let col = unsafe { ptx::ctaid_x() * bx + ptx::tid_x() };
    let row = unsafe { ptx::ctaid_y() * by + ptx::tid_y() };
    if row >= params.m || col >= params.n {
        return;
    }

    let a_row = params.a_va + ((row * params.k) as u64) * 4;
    let b_row = params.b_va + ((col * params.k) as u64) * 4;
    let mut acc = 0.0f32;
    let mut kk = 0u32;
    while kk < params.k {
        let off = (kk as u64) * 4;
        acc = unsafe { ptx::fma_f32(ptx::ldg_f32(a_row + off), ptx::ldg_f32(b_row + off), acc) };
        kk += 1;
    }
    if params.bias_va != 0 {
        acc += unsafe { ptx::ldg_f32(params.bias_va + (col as u64) * 4) };
    }
    let mut out = unsafe { ptx::apply_act(acc, params.act_mode) };
    if params.residual_va != 0 {
        out += unsafe { ptx::ldg_f32(params.residual_va + ((row * params.n + col) as u64) * 4) };
    }
    unsafe { ptx::stg_f32(params.c_va + ((row * c_stride + col) as u64) * 4, out) };
}

// ============================================================================
// Kernel 8: `3x3` (`stride=1, pad=1, bias=0`) NHWC 2D Convolution (`C2f` Bottleneck)
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn conv3x3_nhwc_f32_kernel(params: Conv3x3NhwcParams) {
    let hw = params.h * params.w;
    let total = hw * params.c_out;
    if total == 0 || params.c_out == 0 || params.w == 0 {
        return;
    }

    let in_s = if params.in_stride != 0 {
        params.in_stride
    } else {
        params.c_in
    };

    // Double-buffered `HFMA2` 64x64 Implicit-GEMM path (`blockDim == (8, 16)`, pre-packed FP16 weights)
    if unsafe { ptx::ntid_x() } == 8
        && unsafe { ptx::ntid_y() } == 16
        && params.weight_packed_f16 != 0
    {
        let tx = unsafe { ptx::tid_x() }; // 0..7
        let ty = unsafe { ptx::tid_y() }; // 0..15
        let tid = ty * 8 + tx; // 0..127

        let k_total = params.c_in * 9;
        let k_tiles = (k_total + 15) >> 4;
        if k_tiles == 0 {
            return;
        }
        let tile_m_base = unsafe { ptx::ctaid_y() } * 64;
        let tile_n_base = unsafe { ptx::ctaid_x() } * 64;

        let b_nt_base = params.weight_va + ((unsafe { ptx::ctaid_x() } * k_tiles) as u64) * 2048;
        let b_smem_thread_off = ((tid >> 3) * 144) + ((tid & 7) * 16);

        let a_row_local = tid >> 1; // 0..63
        let a_k_half = (tid & 1) * 8; // 0 or 8
        let a_yx = tile_m_base + a_row_local;
        let ay = unsafe { ptx::div_u32(a_yx, params.w) } as i32;
        let ax = unsafe { ptx::rem_u32(a_yx, params.w) } as i32;
        let h_i = params.h as i32;
        let w_i = params.w as i32;
        let a_smem_base_off = (a_k_half * 144) + (a_row_local * 2);

        let fetch_im2col = |kk: u32| -> f32 {
            if a_yx < hw && kk < k_total {
                let ci = unsafe { ptx::div_u32(kk, 9) };
                let rem9 = unsafe { ptx::rem_u32(kk, 9) };
                let ky = (unsafe { ptx::div_u32(rem9, 3) } as i32) - 1;
                let kx = (unsafe { ptx::rem_u32(rem9, 3) } as i32) - 1;
                let iy = ay + ky;
                let ix = ax + kx;
                if iy >= 0 && iy < h_i && ix >= 0 && ix < w_i {
                    let pix_off = (((iy as u32) * params.w + (ix as u32)) * in_s + ci) as u64;
                    unsafe { ptx::ldg_f32(params.input_va + pix_off * 4) }
                } else {
                    0.0
                }
            } else {
                0.0
            }
        };

        macro_rules! fetch_conv_a8 {
            ($kt:expr) => {{
                let gk = ($kt * 16) + a_k_half;
                (
                    fetch_im2col(gk),
                    fetch_im2col(gk + 1),
                    fetch_im2col(gk + 2),
                    fetch_im2col(gk + 3),
                    fetch_im2col(gk + 4),
                    fetch_im2col(gk + 5),
                    fetch_im2col(gk + 6),
                    fetch_im2col(gk + 7),
                )
            }};
        }

        macro_rules! store_conv_a8_smem {
            ($buf_off:expr, $av:expr) => {{
                let base = $buf_off + a_smem_base_off;
                unsafe {
                    ptx::smem_a_store_f16_from_f32(base, $av.0);
                    ptx::smem_a_store_f16_from_f32(base + 144, $av.1);
                    ptx::smem_a_store_f16_from_f32(base + 288, $av.2);
                    ptx::smem_a_store_f16_from_f32(base + 432, $av.3);
                    ptx::smem_a_store_f16_from_f32(base + 576, $av.4);
                    ptx::smem_a_store_f16_from_f32(base + 720, $av.5);
                    ptx::smem_a_store_f16_from_f32(base + 864, $av.6);
                    ptx::smem_a_store_f16_from_f32(base + 1008, $av.7);
                }
            }};
        }

        {
            let bv0 = unsafe { ptx::ldg_v4_u32(b_nt_base + (tid as u64) * 16) };
            let av0 = fetch_conv_a8!(0u32);
            unsafe { ptx::smem_b_store_v4_u32(b_smem_thread_off, bv0) };
            store_conv_a8_smem!(0u32, av0);
            unsafe { ptx::bar_sync_0() };
        }

        let (mut f00, mut f01, mut f02, mut f03, mut f04, mut f05, mut f06, mut f07) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut f10, mut f11, mut f12, mut f13, mut f14, mut f15, mut f16, mut f17) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut f20, mut f21, mut f22, mut f23, mut f24, mut f25, mut f26, mut f27) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut f30, mut f31, mut f32_, mut f33, mut f34, mut f35, mut f36, mut f37) =
            (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let (mut h00, mut h01, mut h02, mut h03) = (0u32, 0u32, 0u32, 0u32);
        let (mut h10, mut h11, mut h12, mut h13) = (0u32, 0u32, 0u32, 0u32);
        let (mut h20, mut h21, mut h22, mut h23) = (0u32, 0u32, 0u32, 0u32);
        let (mut h30, mut h31, mut h32, mut h33) = (0u32, 0u32, 0u32, 0u32);

        let m_smem_col = ty * 8;
        let n_smem_col = tx * 16;
        let mut buf: u32 = 0;
        let mut kt: u32 = 0;

        while kt < k_tiles {
            let has_next = (kt + 1) < k_tiles;
            let (nb, na) = if has_next {
                let next_b = unsafe {
                    ptx::ldg_v4_u32(b_nt_base + ((kt + 1) as u64) * 2048 + (tid as u64) * 16)
                };
                let next_a = fetch_conv_a8!(kt + 1);
                (next_b, next_a)
            } else {
                ((0, 0, 0, 0), (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
            };

            let cur_off = buf * 2304;
            macro_rules! conv_hfma_step {
                ($t:expr) => {{
                    let a_off = cur_off + ($t * 144) + m_smem_col;
                    let b_off = cur_off + ($t * 144) + n_smem_col;
                    let (a01, a23) = unsafe { ptx::smem_a_load_v2_u32(a_off) };
                    let (b01, b23, b45, b67) = unsafe { ptx::smem_b_load_v4_u32(b_off) };
                    unsafe {
                        ptx::hfma2_2x4(
                            a01, b01, b23, b45, b67, &mut h00, &mut h01, &mut h02, &mut h03,
                            &mut h10, &mut h11, &mut h12, &mut h13,
                        );
                        ptx::hfma2_2x4(
                            a23, b01, b23, b45, b67, &mut h20, &mut h21, &mut h22, &mut h23,
                            &mut h30, &mut h31, &mut h32, &mut h33,
                        );
                    }
                }};
            }

            conv_hfma_step!(0);
            conv_hfma_step!(1);
            conv_hfma_step!(2);
            conv_hfma_step!(3);
            conv_hfma_step!(4);
            conv_hfma_step!(5);
            conv_hfma_step!(6);
            conv_hfma_step!(7);
            conv_hfma_step!(8);
            conv_hfma_step!(9);
            conv_hfma_step!(10);
            conv_hfma_step!(11);
            conv_hfma_step!(12);
            conv_hfma_step!(13);
            conv_hfma_step!(14);
            conv_hfma_step!(15);

            if ((kt & 3) == 3) || !has_next {
                macro_rules! flush_conv_pair {
                    ($h:ident, $fa:ident, $fb:ident) => {{
                        let (lo, hi) = unsafe { ptx::unpack_f16x2_to_f32x2($h) };
                        $fa += lo;
                        $fb += hi;
                        $h = 0;
                    }};
                }
                flush_conv_pair!(h00, f00, f01);
                flush_conv_pair!(h01, f02, f03);
                flush_conv_pair!(h02, f04, f05);
                flush_conv_pair!(h03, f06, f07);
                flush_conv_pair!(h10, f10, f11);
                flush_conv_pair!(h11, f12, f13);
                flush_conv_pair!(h12, f14, f15);
                flush_conv_pair!(h13, f16, f17);
                flush_conv_pair!(h20, f20, f21);
                flush_conv_pair!(h21, f22, f23);
                flush_conv_pair!(h22, f24, f25);
                flush_conv_pair!(h23, f26, f27);
                flush_conv_pair!(h30, f30, f31);
                flush_conv_pair!(h31, f32_, f33);
                flush_conv_pair!(h32, f34, f35);
                flush_conv_pair!(h33, f36, f37);
            }

            if has_next {
                let next_buf = buf ^ 1;
                let next_off = next_buf * 2304;
                unsafe { ptx::smem_b_store_v4_u32(next_off + b_smem_thread_off, nb) };
                store_conv_a8_smem!(next_off, na);
                buf = next_buf;
                unsafe { ptx::bar_sync_0() };
            }
            kt += 1;
        }

        let row_base = tile_m_base + ty * 4;
        let col_base = tile_n_base + tx * 8;
        let can_vec_out =
            col_base + 7 < params.c_out && (params.c_out & 3) == 0 && (params.output_va & 15) == 0;

        if can_vec_out {
            macro_rules! store_conv_v8 {
                ($r_off:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr, $a4:expr, $a5:expr, $a6:expr, $a7:expr) => {{
                    let row = row_base + $r_off;
                    if row < hw {
                        let c_ptr = params.output_va + ((row * params.c_out + col_base) as u64) * 4;
                        unsafe {
                            ptx::stg_v4_f32(c_ptr, ($a0, $a1, $a2, $a3));
                            ptx::stg_v4_f32(c_ptr + 16, ($a4, $a5, $a6, $a7));
                        }
                    }
                }};
            }
            store_conv_v8!(0, f00, f01, f02, f03, f04, f05, f06, f07);
            store_conv_v8!(1, f10, f11, f12, f13, f14, f15, f16, f17);
            store_conv_v8!(2, f20, f21, f22, f23, f24, f25, f26, f27);
            store_conv_v8!(3, f30, f31, f32_, f33, f34, f35, f36, f37);
            return;
        }

        macro_rules! store_conv_cell8 {
            ($r_off:expr, $c_off:expr, $acc:expr) => {{
                let row = row_base + $r_off;
                let col = col_base + $c_off;
                if row < hw && col < params.c_out {
                    unsafe {
                        ptx::stg_f32(params.output_va + ((row * params.c_out + col) as u64) * 4, $acc);
                    }
                }
            }};
        }
        macro_rules! store_conv_row8 {
            ($r_off:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr, $a4:expr, $a5:expr, $a6:expr, $a7:expr) => {{
                store_conv_cell8!($r_off, 0, $a0);
                store_conv_cell8!($r_off, 1, $a1);
                store_conv_cell8!($r_off, 2, $a2);
                store_conv_cell8!($r_off, 3, $a3);
                store_conv_cell8!($r_off, 4, $a4);
                store_conv_cell8!($r_off, 5, $a5);
                store_conv_cell8!($r_off, 6, $a6);
                store_conv_cell8!($r_off, 7, $a7);
            }};
        }
        store_conv_row8!(0, f00, f01, f02, f03, f04, f05, f06, f07);
        store_conv_row8!(1, f10, f11, f12, f13, f14, f15, f16, f17);
        store_conv_row8!(2, f20, f21, f22, f23, f24, f25, f26, f27);
        store_conv_row8!(3, f30, f31, f32_, f33, f34, f35, f36, f37);
        return;
    }

    // Fast Shared-Memory 64x64 Implicit-GEMM path (`blockDim == (16, 16)`, `4x4` register tile/thread)
    if unsafe { ptx::ntid_x() } == 16 && unsafe { ptx::ntid_y() } == 16 {
        let tx = unsafe { ptx::tid_x() };
        let ty = unsafe { ptx::tid_y() };
        let tid = ty * 16 + tx;

        let k_total = params.c_in * 9;
        let tile_m_base = unsafe { ptx::ctaid_y() } * 64;
        let tile_n_base = unsafe { ptx::ctaid_x() } * 64;

        let load_row = tid >> 2; // 0..63
        let load_k_off = (tid & 3) * 4; // 0, 4, 8, 12

        let a_yx = tile_m_base + load_row;
        let ay = unsafe { ptx::div_u32(a_yx, params.w) } as i32;
        let ax = unsafe { ptx::rem_u32(a_yx, params.w) } as i32;
        let h_i = params.h as i32;
        let w_i = params.w as i32;

        let b_co = tile_n_base + load_row;
        let m_byte_off = ty * 16;
        let n_byte_off = tx * 16;

        let mut acc00 = 0.0f32;
        let mut acc01 = 0.0f32;
        let mut acc02 = 0.0f32;
        let mut acc03 = 0.0f32;
        let mut acc10 = 0.0f32;
        let mut acc11 = 0.0f32;
        let mut acc12 = 0.0f32;
        let mut acc13 = 0.0f32;
        let mut acc20 = 0.0f32;
        let mut acc21 = 0.0f32;
        let mut acc22 = 0.0f32;
        let mut acc23 = 0.0f32;
        let mut acc30 = 0.0f32;
        let mut acc31 = 0.0f32;
        let mut acc32 = 0.0f32;
        let mut acc33 = 0.0f32;

        let mut k_tile = 0u32;
        while k_tile < k_total {
            let gk = k_tile + load_k_off;
            let mut j = 0u32;
            while j < 4 {
                let kk = gk + j;
                let a_val = if a_yx < hw && kk < k_total {
                    let ci = unsafe { ptx::div_u32(kk, 9) };
                    let rem9 = unsafe { ptx::rem_u32(kk, 9) };
                    let ky = (unsafe { ptx::div_u32(rem9, 3) } as i32) - 1;
                    let kx = (unsafe { ptx::rem_u32(rem9, 3) } as i32) - 1;
                    let iy = ay + ky;
                    let ix = ax + kx;
                    if iy >= 0 && iy < h_i && ix >= 0 && ix < w_i {
                        let pix_off = (((iy as u32) * params.w + (ix as u32)) * in_s + ci) as u64;
                        unsafe { ptx::ldg_f32(params.input_va + pix_off * 4) }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let b_val = if b_co < params.c_out && kk < k_total {
                    unsafe { ptx::ldg_f32(params.weight_va + ((b_co * k_total + kk) as u64) * 4) }
                } else {
                    0.0
                };
                let dst_off = ((load_k_off + j) * 68 + load_row) * 4;
                unsafe {
                    ptx::smem_a_store_f32(dst_off, a_val);
                    ptx::smem_b_store_f32(dst_off, b_val);
                }
                j += 1;
            }

            unsafe { ptx::bar_sync_0() };

            macro_rules! conv_step {
                ($t:expr) => {{
                    let row_off: u32 = ($t * 272) + m_byte_off;
                    let col_off: u32 = ($t * 272) + n_byte_off;
                    let (a0, a1, a2, a3) = unsafe { ptx::smem_a_load_v4(row_off) };
                    let (b0, b1, b2, b3) = unsafe { ptx::smem_b_load_v4(col_off) };
                    acc00 = unsafe { ptx::fma_f32(a0, b0, acc00) };
                    acc01 = unsafe { ptx::fma_f32(a0, b1, acc01) };
                    acc02 = unsafe { ptx::fma_f32(a0, b2, acc02) };
                    acc03 = unsafe { ptx::fma_f32(a0, b3, acc03) };
                    acc10 = unsafe { ptx::fma_f32(a1, b0, acc10) };
                    acc11 = unsafe { ptx::fma_f32(a1, b1, acc11) };
                    acc12 = unsafe { ptx::fma_f32(a1, b2, acc12) };
                    acc13 = unsafe { ptx::fma_f32(a1, b3, acc13) };
                    acc20 = unsafe { ptx::fma_f32(a2, b0, acc20) };
                    acc21 = unsafe { ptx::fma_f32(a2, b1, acc21) };
                    acc22 = unsafe { ptx::fma_f32(a2, b2, acc22) };
                    acc23 = unsafe { ptx::fma_f32(a2, b3, acc23) };
                    acc30 = unsafe { ptx::fma_f32(a3, b0, acc30) };
                    acc31 = unsafe { ptx::fma_f32(a3, b1, acc31) };
                    acc32 = unsafe { ptx::fma_f32(a3, b2, acc32) };
                    acc33 = unsafe { ptx::fma_f32(a3, b3, acc33) };
                }};
            }

            conv_step!(0);
            conv_step!(1);
            conv_step!(2);
            conv_step!(3);
            conv_step!(4);
            conv_step!(5);
            conv_step!(6);
            conv_step!(7);
            conv_step!(8);
            conv_step!(9);
            conv_step!(10);
            conv_step!(11);
            conv_step!(12);
            conv_step!(13);
            conv_step!(14);
            conv_step!(15);

            unsafe { ptx::bar_sync_0() };
            k_tile += 16;
        }

        let row_base = tile_m_base + ty * 4;
        let col_base = tile_n_base + tx * 4;
        macro_rules! store_conv {
            ($r_off:expr, $c_off:expr, $acc:expr) => {{
                let row = row_base + $r_off;
                let col = col_base + $c_off;
                if row < hw && col < params.c_out {
                    unsafe {
                        ptx::stg_f32(params.output_va + ((row * params.c_out + col) as u64) * 4, $acc);
                    }
                }
            }};
        }

        store_conv!(0, 0, acc00);
        store_conv!(0, 1, acc01);
        store_conv!(0, 2, acc02);
        store_conv!(0, 3, acc03);
        store_conv!(1, 0, acc10);
        store_conv!(1, 1, acc11);
        store_conv!(1, 2, acc12);
        store_conv!(1, 3, acc13);
        store_conv!(2, 0, acc20);
        store_conv!(2, 1, acc21);
        store_conv!(2, 2, acc22);
        store_conv!(2, 3, acc23);
        store_conv!(3, 0, acc30);
        store_conv!(3, 1, acc31);
        store_conv!(3, 2, acc32);
        store_conv!(3, 3, acc33);
        return;
    }

    let idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    if idx >= total {
        return;
    }

    let yx = unsafe { ptx::div_u32(idx, params.c_out) };
    let co = unsafe { ptx::rem_u32(idx, params.c_out) };
    let y = unsafe { ptx::div_u32(yx, params.w) } as i32;
    let x = unsafe { ptx::rem_u32(yx, params.w) } as i32;
    let h_i = params.h as i32;
    let w_i = params.w as i32;

    let w_co_base = params.weight_va + ((co * params.c_in * 9) as u64) * 4;
    let mut acc = 0.0f32;

    let mut ky = 0i32;
    while ky < 3 {
        let iy = y + ky - 1;
        if iy >= 0 && iy < h_i {
            let mut kx = 0i32;
            while kx < 3 {
                let ix = x + kx - 1;
                if ix >= 0 && ix < w_i {
                    let in_pix_base =
                        params.input_va + ((((iy as u32) * params.w + (ix as u32)) * in_s) as u64) * 4;
                    let k_off = (ky * 3 + kx) as u32;
                    let mut ci = 0u32;
                    while ci < params.c_in {
                        let iv = unsafe { ptx::ldg_f32(in_pix_base + (ci as u64) * 4) };
                        let wv = unsafe { ptx::ldg_f32(w_co_base + ((ci * 9 + k_off) as u64) * 4) };
                        acc = unsafe { ptx::fma_f32(iv, wv, acc) };
                        ci += 1;
                    }
                }
                kx += 1;
            }
        }
        ky += 1;
    }

    unsafe { ptx::stg_f32(params.output_va + (idx as u64) * 4, acc) };
}

// ============================================================================
// Kernel 9: Batched Online-Softmax FlashAttention (Windowed & Global, 0 Stack Spill)
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn dinov2_flash_attn_kernel(params: DinoV2FlashAttnParams) {
    let batches = if params.batch_count > 1 {
        params.batch_count
    } else {
        1
    };
    let qh_per_batch = params.seq_len * params.num_heads;
    let total_bqh = batches * qh_per_batch;
    if total_bqh == 0 || params.num_heads == 0 || params.head_dim == 0 {
        return;
    }

    let d_model = params.num_heads * params.head_dim;
    let in_stride = if params.qkv_stride != 0 {
        params.qkv_stride
    } else {
        d_model
    };

    // Ultra-fast `BR = 64` queries (`4` queries/thread) x `BC = 16` keys Shared-Memory Tiled FlashAttention-2
    // (`blockDim = (16, 16)`, `f16` SMEM + `HFMA2` `QK^T` + full IEEE-754 `FP32` Online Softmax & `PV`)
    if unsafe { ptx::ntid_x() } == 16
        && unsafe { ptx::ntid_y() } == 16
        && (params.head_dim == 32 || params.head_dim == 64)
        && ((params.q_va | params.k_va | params.v_va | params.out_va) & 15) == 0
        && (in_stride & 3) == 0
    {
        let tx = unsafe { ptx::tid_x() }; // 0..15
        let ty = unsafe { ptx::tid_y() }; // 0..15
        let tid = ty * 16 + tx; // 0..255

        let q_tiles = (params.seq_len + 63) >> 6;
        let bh_tiles = params.num_heads * q_tiles;
        let cta = unsafe { ptx::ctaid_x() };
        if cta >= batches * bh_tiles {
            return;
        }

        let b_idx = unsafe { ptx::div_u32(cta, bh_tiles) };
        let bh_rem = unsafe { ptx::rem_u32(cta, bh_tiles) };
        let head_idx = unsafe { ptx::div_u32(bh_rem, q_tiles) };
        let q_tile_base = unsafe { ptx::rem_u32(bh_rem, q_tiles) } * 64;

        let in_batch_off = ((b_idx * params.seq_len * in_stride) as u64) * 4;
        let out_batch_off = ((b_idx * params.seq_len * d_model) as u64) * 4;
        let head_off = ((head_idx * params.head_dim) as u64) * 4;

        // Cooperative `LDG.128` -> `f16x2` `STS.64` load of `Q_tile [64, head_dim]` into `smem_fa_q [64][72]` (`9216` B)
        let kv_row = tid >> 4; // 0..15
        let kv_col = (tid & 15) * 4; // 0, 4, ..., 60
        if kv_col < params.head_dim {
            macro_rules! load_q_sub {
                ($r_add:expr) => {{
                    let r_loc = kv_row + $r_add;
                    let gq = q_tile_base + r_loc;
                    let qv = if gq < params.seq_len {
                        let addr = params.q_va
                            + in_batch_off
                            + ((gq * in_stride) as u64) * 4
                            + head_off
                            + (kv_col as u64) * 4;
                        unsafe { ptx::ldg_v4_f32(addr) }
                    } else {
                        (0.0, 0.0, 0.0, 0.0)
                    };
                    let qu = unsafe {
                        (
                            ptx::pack_f32x2_to_f16x2(qv.0, qv.1),
                            ptx::pack_f32x2_to_f16x2(qv.2, qv.3),
                        )
                    };
                    unsafe { ptx::smem_q_store_v2_u32(r_loc * 144 + kv_col * 2, qu) };
                }};
            }
            load_q_sub!(0);
            load_q_sub!(16);
            load_q_sub!(32);
            load_q_sub!(48);
        }

        unsafe { ptx::bar_sync_0() };

        let q0 = ty * 4;
        let q1 = q0 + 1;
        let q2 = q0 + 2;
        let q3 = q0 + 3;
        let c_base = tx * 4;

        let (mut m_prev0, mut l_prev0) = (-1.0e30f32, 0.0f32);
        let (mut acc0_0, mut acc0_1, mut acc0_2, mut acc0_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut m_prev1, mut l_prev1) = (-1.0e30f32, 0.0f32);
        let (mut acc1_0, mut acc1_1, mut acc1_2, mut acc1_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut m_prev2, mut l_prev2) = (-1.0e30f32, 0.0f32);
        let (mut acc2_0, mut acc2_1, mut acc2_2, mut acc2_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut m_prev3, mut l_prev3) = (-1.0e30f32, 0.0f32);
        let (mut acc3_0, mut acc3_1, mut acc3_2, mut acc3_3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let half_base = (ty & 1) * 16;
        let q0_row_off = q0 * 144;
        let q1_row_off = q1 * 144;
        let q2_row_off = q2 * 144;
        let q3_row_off = q3 * 144;
        let k_row_off = tx * 144;
        let c_byte_off = if c_base < params.head_dim { c_base * 2 } else { 0 };

        let mut k_tile = 0u32;
        while k_tile < params.seq_len {
            // 1. Stream `K_tile [16, head_dim]` -> `smem_tile_b` (`f16`) and `V_tile [16, head_dim]` -> `smem_tile_a` (`f16`)
            if kv_col < params.head_dim {
                let gk = k_tile + kv_row;
                let (kv, vv) = if gk < params.seq_len {
                    let row_off =
                        in_batch_off + ((gk * in_stride) as u64) * 4 + head_off + (kv_col as u64) * 4;
                    unsafe {
                        (
                            ptx::ldg_v4_f32(params.k_va + row_off),
                            ptx::ldg_v4_f32(params.v_va + row_off),
                        )
                    }
                } else {
                    ((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0))
                };
                let sm_off = kv_row * 144 + kv_col * 2;
                unsafe {
                    let ku = (
                        ptx::pack_f32x2_to_f16x2(kv.0, kv.1),
                        ptx::pack_f32x2_to_f16x2(kv.2, kv.3),
                    );
                    let vu = (
                        ptx::pack_f32x2_to_f16x2(vv.0, vv.1),
                        ptx::pack_f32x2_to_f16x2(vv.2, vv.3),
                    );
                    ptx::smem_b_store_v2_u32(sm_off, ku);
                    ptx::smem_a_store_v2_u32(sm_off, vu);
                }
            }

            unsafe { ptx::bar_sync_0() };

            // 2. Compute `S_tile [64, 16]` (`4` queries x `1` key per thread via `LDS.128` + `HFMA2`)
            let k_valid = (k_tile + tx) < params.seq_len;
            let (score0, score1, score2, score3) = if k_valid {
                let (mut hd0, mut hd1, mut hd2, mut hd3) = (0u32, 0u32, 0u32, 0u32);
                macro_rules! qk_hfma_step {
                    ($st:expr) => {{
                        let doff: u32 = $st * 16;
                        let kv8 = unsafe { ptx::smem_b_load_v4_u32(k_row_off + doff) };
                        let qa8 = unsafe { ptx::smem_q_load_v4_u32(q0_row_off + doff) };
                        let qb8 = unsafe { ptx::smem_q_load_v4_u32(q1_row_off + doff) };
                        let qc8 = unsafe { ptx::smem_q_load_v4_u32(q2_row_off + doff) };
                        let qd8 = unsafe { ptx::smem_q_load_v4_u32(q3_row_off + doff) };
                        hd0 = unsafe { ptx::hfma2_dot8(qa8, kv8, hd0) };
                        hd1 = unsafe { ptx::hfma2_dot8(qb8, kv8, hd1) };
                        hd2 = unsafe { ptx::hfma2_dot8(qc8, kv8, hd2) };
                        hd3 = unsafe { ptx::hfma2_dot8(qd8, kv8, hd3) };
                    }};
                }
                if params.head_dim == 64 {
                    qk_hfma_step!(0);
                    qk_hfma_step!(1);
                    qk_hfma_step!(2);
                    qk_hfma_step!(3);
                    qk_hfma_step!(4);
                    qk_hfma_step!(5);
                    qk_hfma_step!(6);
                    qk_hfma_step!(7);
                } else {
                    qk_hfma_step!(0);
                    qk_hfma_step!(1);
                    qk_hfma_step!(2);
                    qk_hfma_step!(3);
                }
                let (d0a, d0b) = unsafe { ptx::unpack_f16x2_to_f32x2(hd0) };
                let (d1a, d1b) = unsafe { ptx::unpack_f16x2_to_f32x2(hd1) };
                let (d2a, d2b) = unsafe { ptx::unpack_f16x2_to_f32x2(hd2) };
                let (d3a, d3b) = unsafe { ptx::unpack_f16x2_to_f32x2(hd3) };
                (
                    (d0a + d0b) * params.scale,
                    (d1a + d1b) * params.scale,
                    (d2a + d2b) * params.scale,
                    (d3a + d3b) * params.scale,
                )
            } else {
                (-1.0e30f32, -1.0e30f32, -1.0e30f32, -1.0e30f32)
            };

            // 3. Full IEEE-754 `FP32` Online-Softmax update for all 4 queries
            macro_rules! softmax_update {
                ($sc:expr, $m_prev:ident, $l_prev:ident, $a0:ident, $a1:ident, $a2:ident, $a3:ident) => {{
                    let tmax = unsafe { ptx::halfwarp_allreduce_max_f32($sc) };
                    let m_new = if tmax > $m_prev { tmax } else { $m_prev };
                    let alpha = unsafe { ptx::exp_f32($m_prev - m_new) };
                    let beta = if k_valid {
                        unsafe { ptx::exp_f32($sc - m_new) }
                    } else {
                        0.0
                    };
                    let tsum = unsafe { ptx::halfwarp_allreduce_sum_f32(beta) };
                    $l_prev = unsafe { ptx::fma_f32($l_prev, alpha, tsum) };
                    $m_prev = m_new;
                    $a0 *= alpha;
                    $a1 *= alpha;
                    $a2 *= alpha;
                    $a3 *= alpha;
                    beta
                }};
            }

            let beta0 = softmax_update!(score0, m_prev0, l_prev0, acc0_0, acc0_1, acc0_2, acc0_3);
            let beta1 = softmax_update!(score1, m_prev1, l_prev1, acc1_0, acc1_1, acc1_2, acc1_3);
            let beta2 = softmax_update!(score2, m_prev2, l_prev2, acc2_0, acc2_1, acc2_2, acc2_3);
            let beta3 = softmax_update!(score3, m_prev3, l_prev3, acc3_0, acc3_1, acc3_2, acc3_3);

            // 4. Accumulate `P_tile [64, 16] * V_tile [16, head_dim]` sharing 1 `LDS.64` across 4 queries!
            macro_rules! pv_step4 {
                ($kk:expr) => {{
                    let p0 = unsafe { ptx::warp_shfl_idx_f32(beta0, half_base + $kk) };
                    let p1 = unsafe { ptx::warp_shfl_idx_f32(beta1, half_base + $kk) };
                    let p2 = unsafe { ptx::warp_shfl_idx_f32(beta2, half_base + $kk) };
                    let p3 = unsafe { ptx::warp_shfl_idx_f32(beta3, half_base + $kk) };
                    let (vu0, vu1) = unsafe { ptx::smem_a_load_v2_u32(($kk * 144) + c_byte_off) };
                    let (v0, v1) = unsafe { ptx::unpack_f16x2_to_f32x2(vu0) };
                    let (v2, v3) = unsafe { ptx::unpack_f16x2_to_f32x2(vu1) };
                    acc0_0 = unsafe { ptx::fma_f32(p0, v0, acc0_0) };
                    acc0_1 = unsafe { ptx::fma_f32(p0, v1, acc0_1) };
                    acc0_2 = unsafe { ptx::fma_f32(p0, v2, acc0_2) };
                    acc0_3 = unsafe { ptx::fma_f32(p0, v3, acc0_3) };
                    acc1_0 = unsafe { ptx::fma_f32(p1, v0, acc1_0) };
                    acc1_1 = unsafe { ptx::fma_f32(p1, v1, acc1_1) };
                    acc1_2 = unsafe { ptx::fma_f32(p1, v2, acc1_2) };
                    acc1_3 = unsafe { ptx::fma_f32(p1, v3, acc1_3) };
                    acc2_0 = unsafe { ptx::fma_f32(p2, v0, acc2_0) };
                    acc2_1 = unsafe { ptx::fma_f32(p2, v1, acc2_1) };
                    acc2_2 = unsafe { ptx::fma_f32(p2, v2, acc2_2) };
                    acc2_3 = unsafe { ptx::fma_f32(p2, v3, acc2_3) };
                    acc3_0 = unsafe { ptx::fma_f32(p3, v0, acc3_0) };
                    acc3_1 = unsafe { ptx::fma_f32(p3, v1, acc3_1) };
                    acc3_2 = unsafe { ptx::fma_f32(p3, v2, acc3_2) };
                    acc3_3 = unsafe { ptx::fma_f32(p3, v3, acc3_3) };
                }};
            }
            pv_step4!(0);
            pv_step4!(1);
            pv_step4!(2);
            pv_step4!(3);
            pv_step4!(4);
            pv_step4!(5);
            pv_step4!(6);
            pv_step4!(7);
            pv_step4!(8);
            pv_step4!(9);
            pv_step4!(10);
            pv_step4!(11);
            pv_step4!(12);
            pv_step4!(13);
            pv_step4!(14);
            pv_step4!(15);

            unsafe { ptx::bar_sync_0() };
            k_tile += 16;
        }

        if c_base < params.head_dim {
            macro_rules! write_q_out {
                ($q_loc:expr, $l_p:expr, $a0:expr, $a1:expr, $a2:expr, $a3:expr) => {{
                    let gq = q_tile_base + $q_loc;
                    if gq < params.seq_len {
                        let inv_l = unsafe { ptx::rcp_f32($l_p) };
                        let out_addr = params.out_va
                            + out_batch_off
                            + ((gq * d_model) as u64) * 4
                            + head_off
                            + (c_base as u64) * 4;
                        unsafe {
                            ptx::stg_v4_f32(
                                out_addr,
                                ($a0 * inv_l, $a1 * inv_l, $a2 * inv_l, $a3 * inv_l),
                            );
                        }
                    }
                }};
            }
            write_q_out!(q0, l_prev0, acc0_0, acc0_1, acc0_2, acc0_3);
            write_q_out!(q1, l_prev1, acc1_0, acc1_1, acc1_2, acc1_3);
            write_q_out!(q2, l_prev2, acc2_0, acc2_1, acc2_2, acc2_3);
            write_q_out!(q3, l_prev3, acc3_0, acc3_1, acc3_2, acc3_3);
        }
        return;
    }

    // Fast 1-pass coalesced Warp-Cooperative Online-Softmax FlashAttention (`blockDim.x == 32`, `head_dim <= 64`)
    if unsafe { ptx::ntid_x() } == 32 && params.head_dim <= 64 {
        let lane = unsafe { ptx::tid_x() };
        let idx = unsafe { ptx::ctaid_x() * ptx::ntid_y() + ptx::tid_y() };
        if idx >= total_bqh {
            return;
        }

        let b_idx = unsafe { ptx::div_u32(idx, qh_per_batch) };
        let qh_rem = unsafe { ptx::rem_u32(idx, qh_per_batch) };
        let q_idx = unsafe { ptx::div_u32(qh_rem, params.num_heads) };
        let head_idx = unsafe { ptx::rem_u32(qh_rem, params.num_heads) };

        let in_batch_off = ((b_idx * params.seq_len * in_stride) as u64) * 4;
        let out_batch_off = ((b_idx * params.seq_len * d_model) as u64) * 4;
        let head_off = ((head_idx * params.head_dim) as u64) * 4;
        let q_base = params.q_va + in_batch_off + ((q_idx * in_stride) as u64) * 4 + head_off;
        let out_base = params.out_va + out_batch_off + ((q_idx * d_model) as u64) * 4 + head_off;

        let c1 = lane + 32;
        let q0 = if lane < params.head_dim {
            unsafe { ptx::ldg_f32(q_base + (lane as u64) * 4) }
        } else {
            0.0
        };
        let q1 = if c1 < params.head_dim {
            unsafe { ptx::ldg_f32(q_base + (c1 as u64) * 4) }
        } else {
            0.0
        };

        let mut m_prev = -1.0e30f32;
        let mut l_prev = 0.0f32;
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;

        let mut k_idx = 0u32;
        while k_idx < params.seq_len {
            let kv_off = in_batch_off + ((k_idx * in_stride) as u64) * 4 + head_off;
            let k_base = params.k_va + kv_off;
            let v_base = params.v_va + kv_off;

            let k0 = if lane < params.head_dim {
                unsafe { ptx::ldg_f32(k_base + (lane as u64) * 4) }
            } else {
                0.0
            };
            let mut part = q0 * k0;
            if c1 < params.head_dim {
                let k1 = unsafe { ptx::ldg_f32(k_base + (c1 as u64) * 4) };
                part = unsafe { ptx::fma_f32(q1, k1, part) };
            }
            let dot = unsafe { ptx::warp_allreduce_sum_f32(part) };
            let score = dot * params.scale;

            let m_new = if score > m_prev { score } else { m_prev };
            let alpha = unsafe { ptx::exp_f32(m_prev - m_new) };
            let beta = unsafe { ptx::exp_f32(score - m_new) };
            l_prev = unsafe { ptx::fma_f32(l_prev, alpha, beta) };
            acc0 *= alpha;
            acc1 *= alpha;
            m_prev = m_new;

            if lane < params.head_dim {
                let v0 = unsafe { ptx::ldg_f32(v_base + (lane as u64) * 4) };
                acc0 = unsafe { ptx::fma_f32(beta, v0, acc0) };
            }
            if c1 < params.head_dim {
                let v1 = unsafe { ptx::ldg_f32(v_base + (c1 as u64) * 4) };
                acc1 = unsafe { ptx::fma_f32(beta, v1, acc1) };
            }
            k_idx += 1;
        }

        let inv_l = unsafe { ptx::rcp_f32(l_prev) };
        if lane < params.head_dim {
            unsafe { ptx::stg_f32(out_base + (lane as u64) * 4, acc0 * inv_l) };
        }
        if c1 < params.head_dim {
            unsafe { ptx::stg_f32(out_base + (c1 as u64) * 4, acc1 * inv_l) };
        }
        return;
    }

    let idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    if idx >= total_bqh {
        return;
    }

    let b_idx = unsafe { ptx::div_u32(idx, qh_per_batch) };
    let qh_rem = unsafe { ptx::rem_u32(idx, qh_per_batch) };
    let q_idx = unsafe { ptx::div_u32(qh_rem, params.num_heads) };
    let head_idx = unsafe { ptx::rem_u32(qh_rem, params.num_heads) };

    let batch_byte_off = ((b_idx * params.seq_len * d_model) as u64) * 4;
    let head_off = (head_idx * params.head_dim) as u64 * 4;
    let q_base = params.q_va + batch_byte_off + (q_idx * d_model) as u64 * 4 + head_off;
    let out_base = params.out_va + batch_byte_off + (q_idx * d_model) as u64 * 4 + head_off;

    // Pass 1: Online-softmax running max `m` and partition function `l` in pure registers
    let mut m_prev = -1.0e30f32;
    let mut l_prev = 0.0f32;
    let mut k_idx = 0u32;
    while k_idx < params.seq_len {
        let k_base = params.k_va + batch_byte_off + (k_idx * d_model) as u64 * 4 + head_off;
        let mut dot = 0.0f32;
        let mut dd = 0u32;
        while dd < params.head_dim {
            let off = (dd as u64) * 4;
            let qv = unsafe { ptx::ldg_f32(q_base + off) };
            let kv = unsafe { ptx::ldg_f32(k_base + off) };
            dot = unsafe { ptx::fma_f32(qv, kv, dot) };
            dd += 1;
        }
        let score = dot * params.scale;
        let m_new = if score > m_prev { score } else { m_prev };
        let alpha = unsafe { ptx::exp_f32(m_prev - m_new) };
        let beta = unsafe { ptx::exp_f32(score - m_new) };
        l_prev = unsafe { ptx::fma_f32(l_prev, alpha, beta) };
        m_prev = m_new;
        k_idx += 1;
    }

    let inv_l = unsafe { ptx::rcp_f32(l_prev) };

    // Pass 2: Accumulate normalized V in 8-wide pure-register tiles (0 stack spill, halves k-passes!)
    let mut d_base = 0u32;
    while d_base < params.head_dim {
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        let mut acc4 = 0.0f32;
        let mut acc5 = 0.0f32;
        let mut acc6 = 0.0f32;
        let mut acc7 = 0.0f32;

        let mut kk = 0u32;
        while kk < params.seq_len {
            let kv_off = batch_byte_off + (kk * d_model) as u64 * 4 + head_off;
            let k_base = params.k_va + kv_off;
            let v_base = params.v_va + kv_off;

            let mut dot = 0.0f32;
            let mut dd = 0u32;
            while dd < params.head_dim {
                let off = (dd as u64) * 4;
                dot = unsafe { ptx::fma_f32(ptx::ldg_f32(q_base + off), ptx::ldg_f32(k_base + off), dot) };
                dd += 1;
            }
            let prob = unsafe { ptx::exp_f32(dot * params.scale - m_prev) } * inv_l;

            acc0 = unsafe { ptx::fma_f32(prob, ptx::ldg_f32(v_base + (d_base as u64) * 4), acc0) };
            if d_base + 1 < params.head_dim {
                acc1 = unsafe { ptx::fma_f32(prob, ptx::ldg_f32(v_base + ((d_base + 1) as u64) * 4), acc1) };
            }
            if d_base + 2 < params.head_dim {
                acc2 = unsafe { ptx::fma_f32(prob, ptx::ldg_f32(v_base + ((d_base + 2) as u64) * 4), acc2) };
            }
            if d_base + 3 < params.head_dim {
                acc3 = unsafe { ptx::fma_f32(prob, ptx::ldg_f32(v_base + ((d_base + 3) as u64) * 4), acc3) };
            }
            if d_base + 4 < params.head_dim {
                acc4 = unsafe { ptx::fma_f32(prob, ptx::ldg_f32(v_base + ((d_base + 4) as u64) * 4), acc4) };
            }
            if d_base + 5 < params.head_dim {
                acc5 = unsafe { ptx::fma_f32(prob, ptx::ldg_f32(v_base + ((d_base + 5) as u64) * 4), acc5) };
            }
            if d_base + 6 < params.head_dim {
                acc6 = unsafe { ptx::fma_f32(prob, ptx::ldg_f32(v_base + ((d_base + 6) as u64) * 4), acc6) };
            }
            if d_base + 7 < params.head_dim {
                acc7 = unsafe { ptx::fma_f32(prob, ptx::ldg_f32(v_base + ((d_base + 7) as u64) * 4), acc7) };
            }
            kk += 1;
        }

        unsafe { ptx::stg_f32(out_base + (d_base as u64) * 4, acc0) };
        if d_base + 1 < params.head_dim {
            unsafe { ptx::stg_f32(out_base + ((d_base + 1) as u64) * 4, acc1) };
        }
        if d_base + 2 < params.head_dim {
            unsafe { ptx::stg_f32(out_base + ((d_base + 2) as u64) * 4, acc2) };
        }
        if d_base + 3 < params.head_dim {
            unsafe { ptx::stg_f32(out_base + ((d_base + 3) as u64) * 4, acc3) };
        }
        if d_base + 4 < params.head_dim {
            unsafe { ptx::stg_f32(out_base + ((d_base + 4) as u64) * 4, acc4) };
        }
        if d_base + 5 < params.head_dim {
            unsafe { ptx::stg_f32(out_base + ((d_base + 5) as u64) * 4, acc5) };
        }
        if d_base + 6 < params.head_dim {
            unsafe { ptx::stg_f32(out_base + ((d_base + 6) as u64) * 4, acc6) };
        }
        if d_base + 7 < params.head_dim {
            unsafe { ptx::stg_f32(out_base + ((d_base + 7) as u64) * 4, acc7) };
        }
        d_base += 8;
    }
}

// ============================================================================
// Kernel 10: Elementwise `f32` Addition (`out[i] = a[i] + b[i]`)
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn elementwise_add_kernel(params: ElementwiseAddParams) {
    let idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    if idx < params.n {
        let off = (idx as u64) * 4;
        let a = unsafe { ptx::ldg_f32(params.a_va + off) };
        let b = unsafe { ptx::ldg_f32(params.b_va + off) };
        unsafe { ptx::stg_f32(params.out_va + off, a + b) };
    }
}

// ============================================================================
// Kernel 11: Two-Stage Encoder Proposal Scoring, Top-K Selection & Anchor Gather
//            Launch with `gridDim = (1,1,1)`, `blockDim = (256,1,1)` (`S <= 2304`).
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn two_stage_topk_gather_kernel(params: TwoStageTopKGatherParams) {
    let tid = unsafe { ptx::tid_x() };
    let nthreads = unsafe { ptx::ntid_x() };
    let total_s = params.grid_h * params.grid_w;
    if total_s == 0 || total_s > 2304 {
        return;
    }

    let inv_w = unsafe { ptx::rcp_f32(params.grid_w as f32) };
    let inv_h = unsafe { ptx::rcp_f32(params.grid_h as f32) };
    let wh = params.base_wh;
    let wh_valid = wh > 0.01 && wh < 0.99;

    // 1. Parallel per-token max class logit + proposal validity mask -> smem_fa_q (9216B = 2304 floats)
    let mut s = tid;
    while s < total_s {
        let gy = unsafe { ptx::div_u32(s, params.grid_w) };
        let gx = unsafe { ptx::rem_u32(s, params.grid_w) };
        let cx = ((gx as f32) + 0.5) * inv_w;
        let cy = ((gy as f32) + 0.5) * inv_h;
        let valid = wh_valid && cx > 0.01 && cx < 0.99 && cy > 0.01 && cy < 0.99;

        let score = if valid {
            let row_base = params.class_logits_va + ((s * params.num_classes) as u64) * 4;
            let mut max_v = -1.0e30f32;
            let mut c = 0u32;
            while c < params.num_classes {
                let v = unsafe { ptx::ldg_f32(row_base + (c as u64) * 4) };
                if v > max_v {
                    max_v = v;
                }
                c += 1;
            }
            max_v
        } else {
            -1.0e35f32
        };

        unsafe { ptx::smem_q_store_f32(s * 4, score) };
        s += nthreads;
    }

    unsafe { ptx::bar_sync_0() };

    // 2. First warp (`tid < 32`) executes 32-way parallel warp-argmax tournament for `k = 0..top_k`
    let max_sel = if total_s < 1152 { total_s } else { 1152 };
    let top_k = if params.top_k <= max_sel {
        params.top_k
    } else {
        max_sel
    };
    if tid < 32 {
        let mut k = 0u32;
        while k < top_k {
            let mut local_best = -1.0e38f32;
            let mut local_idx = u32::MAX;
            let mut idx = tid;
            while idx < total_s {
                let sc = unsafe { ptx::smem_q_load_f32(idx * 4) };
                if sc > local_best || (sc == local_best && idx < local_idx) {
                    local_best = sc;
                    local_idx = idx;
                }
                idx += 32;
            }
            let (_best_sc, best_idx) = unsafe { ptx::warp_allreduce_argmax(local_best, local_idx) };
            if tid == 0 {
                unsafe {
                    ptx::smem_b_store_u32(k * 4, best_idx);
                    ptx::smem_q_store_f32(best_idx * 4, -1.0e38f32);
                }
            }
            // Explicit full-warp memory + execution barrier (required under Volta+ sm_70 ITS
            // so lane 0's shared-memory update is visible before lanes 1..31 enter iteration k+1).
            unsafe { ptx::bar_warp_sync() };
            k += 1;
        }
    }

    unsafe { ptx::bar_sync_0() };

    // 3. All threads gather `mem_norm[best_idx]` -> `tgt_out` and write `prop_out`
    let mut q = 0u32;
    while q < top_k {
        let sel_idx = unsafe { ptx::smem_b_load_u32(q * 4) };
        let gy = unsafe { ptx::div_u32(sel_idx, params.grid_w) };
        let gx = unsafe { ptx::rem_u32(sel_idx, params.grid_w) };
        let cx = ((gx as f32) + 0.5) * inv_w;
        let cy = ((gy as f32) + 0.5) * inv_h;
        let valid = wh_valid && cx > 0.01 && cx < 0.99 && cy > 0.01 && cy < 0.99;

        let mut c = tid;
        while c < params.d_model {
            let val = if valid {
                unsafe { ptx::ldg_f32(params.mem_norm_va + ((sel_idx * params.d_model + c) as u64) * 4) }
            } else {
                0.0
            };
            unsafe { ptx::stg_f32(params.tgt_out_va + ((q * params.d_model + c) as u64) * 4, val) };
            c += nthreads;
        }

        if tid == 0 {
            let p_addr = params.prop_out_va + (q as u64) * 16;
            if valid {
                unsafe {
                    ptx::stg_f32(p_addr, cx);
                    ptx::stg_f32(p_addr + 4, cy);
                    ptx::stg_f32(p_addr + 8, wh);
                    ptx::stg_f32(p_addr + 12, wh);
                }
            } else {
                unsafe {
                    ptx::stg_f32(p_addr, 0.0);
                    ptx::stg_f32(p_addr + 4, 0.0);
                    ptx::stg_f32(p_addr + 8, 0.0);
                    ptx::stg_f32(p_addr + 12, 0.0);
                }
            }
        }
        q += 1;
    }
}

// ============================================================================
// Kernel 12: Two-Stage BBox Reparameterization + 4D Sinusoidal Positional Embed
//            Launch with `gridDim = num_queries`, `blockDim = sine_dim` (`128`).
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn two_stage_refpoint_sine_kernel(
    params: TwoStageRefpointSineParams,
) {
    let q = unsafe { ptx::ctaid_x() };
    let d = unsafe { ptx::tid_x() };
    if q >= params.num_queries || d >= params.sine_dim || params.sine_dim == 0 {
        return;
    }

    let q16 = (q as u64) * 16;
    let pcx = unsafe { ptx::ldg_f32(params.prop_in_va + q16) };
    let pcy = unsafe { ptx::ldg_f32(params.prop_in_va + q16 + 4) };
    let pw = unsafe { ptx::ldg_f32(params.prop_in_va + q16 + 8) };
    let ph = unsafe { ptx::ldg_f32(params.prop_in_va + q16 + 12) };

    let dx = unsafe { ptx::ldg_f32(params.enc_delta_va + q16) };
    let dy = unsafe { ptx::ldg_f32(params.enc_delta_va + q16 + 4) };
    let dw = unsafe { ptx::ldg_f32(params.enc_delta_va + q16 + 8) };
    let dh = unsafe { ptx::ldg_f32(params.enc_delta_va + q16 + 12) };

    // Step 1: Two-stage proposal bbox reparam
    let ts_cx = unsafe { ptx::fma_f32(dx, pw, pcx) };
    let ts_cy = unsafe { ptx::fma_f32(dy, ph, pcy) };
    let ts_w = unsafe { ptx::exp_f32(dw) } * pw;
    let ts_h = unsafe { ptx::exp_f32(dh) } * ph;

    // Step 2: Combine with learned `refpoint_embed.weight[q]`
    let rx = unsafe { ptx::ldg_f32(params.refpoint_embed_va + q16) };
    let ry = unsafe { ptx::ldg_f32(params.refpoint_embed_va + q16 + 4) };
    let rw = unsafe { ptx::ldg_f32(params.refpoint_embed_va + q16 + 8) };
    let rh = unsafe { ptx::ldg_f32(params.refpoint_embed_va + q16 + 12) };

    let ref_cx = unsafe { ptx::fma_f32(rx, ts_w, ts_cx) };
    let ref_cy = unsafe { ptx::fma_f32(ry, ts_h, ts_cy) };
    let ref_w = unsafe { ptx::exp_f32(rw) } * ts_w;
    let ref_h = unsafe { ptx::exp_f32(rh) } * ts_h;

    if d == 0 {
        let out_ref = params.refpoints_out_va + q16;
        unsafe {
            ptx::stg_f32(out_ref, ref_cx);
            ptx::stg_f32(out_ref + 4, ref_cy);
            ptx::stg_f32(out_ref + 8, ref_w);
            ptx::stg_f32(out_ref + 12, ref_h);
        }
    }

    // Step 3: `gen_sineembed_for_position(refpoints, dim=128)` -> `(pos_y, pos_x, pos_w, pos_h)`!
    const TWO_PI: f32 = 6.283185307179586;
    const LOG2_10000: f32 = 13.287712379549449;

    let pair_twice = (d & !1u32) as f32;
    let inv_dim = unsafe { ptx::rcp_f32(params.sine_dim as f32) };
    let exponent = pair_twice * inv_dim;
    let inv_freq = unsafe { ptx::exp2_f32(-exponent * LOG2_10000) };
    let factor = TWO_PI * inv_freq;
    let is_cos = (d & 1) != 0;

    let ay = ref_cy * factor;
    let ax = ref_cx * factor;
    let aw = ref_w * factor;
    let ah = ref_h * factor;

    let vy = if is_cos {
        unsafe { ptx::cos_f32(ay) }
    } else {
        unsafe { ptx::sin_f32(ay) }
    };
    let vx = if is_cos {
        unsafe { ptx::cos_f32(ax) }
    } else {
        unsafe { ptx::sin_f32(ax) }
    };
    let vw = if is_cos {
        unsafe { ptx::cos_f32(aw) }
    } else {
        unsafe { ptx::sin_f32(aw) }
    };
    let vh = if is_cos {
        unsafe { ptx::cos_f32(ah) }
    } else {
        unsafe { ptx::sin_f32(ah) }
    };

    let sdim = params.sine_dim;
    let sine_row = params.sine_out_va + ((q * 4 * sdim) as u64) * 4;
    unsafe {
        ptx::stg_f32(sine_row + (d as u64) * 4, vy);
        ptx::stg_f32(sine_row + ((sdim + d) as u64) * 4, vx);
        ptx::stg_f32(sine_row + ((2 * sdim + d) as u64) * 4, vw);
        ptx::stg_f32(sine_row + ((3 * sdim + d) as u64) * 4, vh);
    }
}

// ============================================================================
// Kernel 13: RF-DETR Multi-Scale Deformable Bilinear Sampling (Generic Pyramid)
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ms_deform_attn_sampling_kernel(params: MsDeformSamplingParams) {
    let idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    let d_model = params.num_heads * params.head_dim;
    let total = params.num_queries * d_model;
    if idx >= total || d_model == 0 || params.head_dim == 0 {
        return;
    }

    let q_idx = unsafe { ptx::div_u32(idx, d_model) };
    let rem = unsafe { ptx::rem_u32(idx, d_model) };
    let h_idx = unsafe { ptx::div_u32(rem, params.head_dim) };

    let lp_stride = params.num_levels * params.num_points;
    let qh_base = (q_idx * params.num_heads + h_idx) * lp_stride;

    let mut acc = 0.0f32;
    let mut lvl = 0u32;
    while lvl < params.num_levels {
        let shape_addr = params.level_shapes_va + (lvl as u64) * 8;
        let lvl_h = unsafe { ptx::ldg_u32(shape_addr) } as i32;
        let lvl_w = unsafe { ptx::ldg_u32(shape_addr + 4) } as i32;
        let lvl_start = unsafe { ptx::ldg_u32(params.level_start_idx_va + (lvl as u64) * 4) };

        let mut pt = 0u32;
        while pt < params.num_points {
            let sample_idx = qh_base + lvl * params.num_points + pt;
            let loc_addr = params.sampling_locs_va + (sample_idx as u64) * 8;
            let loc_x = unsafe { ptx::ldg_f32(loc_addr) };
            let loc_y = unsafe { ptx::ldg_f32(loc_addr + 4) };
            let weight =
                unsafe { ptx::ldg_f32(params.attn_weights_va + (sample_idx as u64) * 4) };

            let im_x = loc_x * (lvl_w as f32) - 0.5;
            let im_y = loc_y * (lvl_h as f32) - 0.5;

            if im_x > -1.0 && im_y > -1.0 && im_x < (lvl_w as f32) && im_y < (lvl_h as f32) {
                let x_low = if im_x >= 0.0 { im_x as i32 } else { -1 };
                let y_low = if im_y >= 0.0 { im_y as i32 } else { -1 };
                let x_high = x_low + 1;
                let y_high = y_low + 1;

                let lx = im_x - (x_low as f32);
                let ly = im_y - (y_low as f32);
                let hx = 1.0 - lx;
                let hy = 1.0 - ly;

                let mut bilinear = 0.0f32;
                if y_low >= 0 && x_low >= 0 {
                    let tok = lvl_start + (y_low as u32) * (lvl_w as u32) + (x_low as u32);
                    let v00 =
                        unsafe { ptx::ldg_f32(params.value_va + ((tok * d_model + rem) as u64) * 4) };
                    bilinear = unsafe { ptx::fma_f32(hy * hx, v00, bilinear) };
                }
                if y_low >= 0 && x_high < lvl_w {
                    let tok = lvl_start + (y_low as u32) * (lvl_w as u32) + (x_high as u32);
                    let v01 =
                        unsafe { ptx::ldg_f32(params.value_va + ((tok * d_model + rem) as u64) * 4) };
                    bilinear = unsafe { ptx::fma_f32(hy * lx, v01, bilinear) };
                }
                if y_high < lvl_h && x_low >= 0 {
                    let tok = lvl_start + (y_high as u32) * (lvl_w as u32) + (x_low as u32);
                    let v10 =
                        unsafe { ptx::ldg_f32(params.value_va + ((tok * d_model + rem) as u64) * 4) };
                    bilinear = unsafe { ptx::fma_f32(ly * hx, v10, bilinear) };
                }
                if y_high < lvl_h && x_high < lvl_w {
                    let tok = lvl_start + (y_high as u32) * (lvl_w as u32) + (x_high as u32);
                    let v11 =
                        unsafe { ptx::ldg_f32(params.value_va + ((tok * d_model + rem) as u64) * 4) };
                    bilinear = unsafe { ptx::fma_f32(ly * lx, v11, bilinear) };
                }

                acc = unsafe { ptx::fma_f32(weight, bilinear, acc) };
            }
            pt += 1;
        }
        lvl += 1;
    }

    unsafe { ptx::stg_f32(params.out_va + (idx as u64) * 4, acc) };
}

// ============================================================================
// Kernel 13b: Fused Decoder Deformable Cross-Attention (4D RefBox + Softmax + Sample)
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn ms_deform_ca_fused_kernel(params: MsDeformCrossAttnParams) {
    let idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    let d_model = params.num_heads * params.head_dim;
    let total = params.num_queries * d_model;
    if idx >= total || d_model == 0 || params.head_dim == 0 || params.num_points == 0 {
        return;
    }

    let q_idx = unsafe { ptx::div_u32(idx, d_model) };
    let rem = unsafe { ptx::rem_u32(idx, d_model) };
    let h_idx = unsafe { ptx::div_u32(rem, params.head_dim) };

    let ref_addr = params.refpoints_va + (q_idx as u64) * 16;
    let rcx = unsafe { ptx::ldg_f32(ref_addr) };
    let rcy = unsafe { ptx::ldg_f32(ref_addr + 4) };
    let rw = unsafe { ptx::ldg_f32(ref_addr + 8) };
    let rh = unsafe { ptx::ldg_f32(ref_addr + 12) };

    let qh_pt_base = (q_idx * params.num_heads + h_idx) * params.num_points;

    // 1. Softmax over `num_points` raw attention logits
    let mut max_logit = -1.0e30f32;
    let mut pt = 0u32;
    while pt < params.num_points {
        let lv = unsafe { ptx::ldg_f32(params.attn_logits_va + ((qh_pt_base + pt) as u64) * 4) };
        if lv > max_logit {
            max_logit = lv;
        }
        pt += 1;
    }

    let mut sum_exp = 0.0f32;
    pt = 0;
    while pt < params.num_points {
        let lv = unsafe { ptx::ldg_f32(params.attn_logits_va + ((qh_pt_base + pt) as u64) * 4) };
        sum_exp += unsafe { ptx::exp_f32(lv - max_logit) };
        pt += 1;
    }
    let inv_sum = unsafe { ptx::rcp_f32(sum_exp) };
    let offset_scale = 0.5 * unsafe { ptx::rcp_f32(params.num_points as f32) };

    let lvl_h = params.spatial_h as i32;
    let lvl_w = params.spatial_w as i32;
    let mut acc = 0.0f32;

    // 2. Compute `loc = ref_cxcy + (offset / n_points) * ref_wh * 0.5` & bilinear sample
    pt = 0;
    while pt < params.num_points {
        let sample_idx = qh_pt_base + pt;
        let lv = unsafe { ptx::ldg_f32(params.attn_logits_va + (sample_idx as u64) * 4) };
        let weight = unsafe { ptx::exp_f32(lv - max_logit) } * inv_sum;

        let off_addr = params.sampling_offsets_va + (sample_idx as u64) * 8;
        let off_x = unsafe { ptx::ldg_f32(off_addr) };
        let off_y = unsafe { ptx::ldg_f32(off_addr + 4) };

        let loc_x = unsafe { ptx::fma_f32(off_x * offset_scale, rw, rcx) };
        let loc_y = unsafe { ptx::fma_f32(off_y * offset_scale, rh, rcy) };

        let im_x = loc_x * (lvl_w as f32) - 0.5;
        let im_y = loc_y * (lvl_h as f32) - 0.5;

        if im_x > -1.0 && im_y > -1.0 && im_x < (lvl_w as f32) && im_y < (lvl_h as f32) {
            let x_low = if im_x >= 0.0 { im_x as i32 } else { -1 };
            let y_low = if im_y >= 0.0 { im_y as i32 } else { -1 };
            let x_high = x_low + 1;
            let y_high = y_low + 1;

            let lx = im_x - (x_low as f32);
            let ly = im_y - (y_low as f32);
            let hx = 1.0 - lx;
            let hy = 1.0 - ly;

            let mut bilinear = 0.0f32;
            if y_low >= 0 && x_low >= 0 {
                let tok = (y_low as u32) * (lvl_w as u32) + (x_low as u32);
                let v00 =
                    unsafe { ptx::ldg_f32(params.value_va + ((tok * d_model + rem) as u64) * 4) };
                bilinear = unsafe { ptx::fma_f32(hy * hx, v00, bilinear) };
            }
            if y_low >= 0 && x_high < lvl_w {
                let tok = (y_low as u32) * (lvl_w as u32) + (x_high as u32);
                let v01 =
                    unsafe { ptx::ldg_f32(params.value_va + ((tok * d_model + rem) as u64) * 4) };
                bilinear = unsafe { ptx::fma_f32(hy * lx, v01, bilinear) };
            }
            if y_high < lvl_h && x_low >= 0 {
                let tok = (y_high as u32) * (lvl_w as u32) + (x_low as u32);
                let v10 =
                    unsafe { ptx::ldg_f32(params.value_va + ((tok * d_model + rem) as u64) * 4) };
                bilinear = unsafe { ptx::fma_f32(ly * hx, v10, bilinear) };
            }
            if y_high < lvl_h && x_high < lvl_w {
                let tok = (y_high as u32) * (lvl_w as u32) + (x_high as u32);
                let v11 =
                    unsafe { ptx::ldg_f32(params.value_va + ((tok * d_model + rem) as u64) * 4) };
                bilinear = unsafe { ptx::fma_f32(ly * lx, v11, bilinear) };
            }

            acc = unsafe { ptx::fma_f32(weight, bilinear, acc) };
        }
        pt += 1;
    }

    unsafe { ptx::stg_f32(params.out_va + (idx as u64) * 4, acc) };
}

// ============================================================================
// Kernel 14: NMS-Free Unified Memory Top-K Decoder & Reparameterized BBox Head
//            Supports parallel 32-lane warp candidate scan when `blockDim.x == 32`.
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn topk_decode_postproc_kernel(params: TopKPostprocParams) {
    let max_k = if (params.top_k as usize) < MAX_TOPK_DETECTIONS {
        params.top_k as usize
    } else {
        MAX_TOPK_DETECTIONS
    };

    let page_ptr = params.output_page_va as *mut TopKOutputPage;
    let dets_base = unsafe { core::ptr::addr_of_mut!((*page_ptr).detections) as *mut TopKDetection };

    // Fast 32-lane parallel coalesced scan + raw-logit pre-filter (`blockDim.x == 32`, `ctaid.x == 0`)
    if unsafe { ptx::ntid_x() } == 32 && unsafe { ptx::ctaid_x() } == 0 {
        let lane = unsafe { ptx::tid_x() };
        let total_qc = params.num_queries * params.num_classes;
        let raw_cut = if params.score_threshold >= 0.25 {
            -1.15f32
        } else if params.score_threshold >= 0.004 {
            -5.60f32
        } else {
            -1.0e30f32
        };

        let lane_base = lane * 24;
        let mut local_cnt = 0u32;
        let mut idx = lane;
        while idx < total_qc {
            let raw_l = unsafe { ptx::ldg_f32(params.class_logits_va + (idx as u64) * 4) };
            if raw_l > raw_cut {
                let score = unsafe { ptx::sigmoid_f32(raw_l) };
                if score > params.score_threshold && max_k > 0 {
                    if local_cnt < 24 {
                        let mut pos = local_cnt;
                        while pos > 0 {
                            let prev_sc = unsafe { ptx::smem_a_load_f32((lane_base + pos - 1) * 4) };
                            if score > prev_sc {
                                let prev_id = unsafe { ptx::smem_b_load_u32((lane_base + pos - 1) * 4) };
                                unsafe {
                                    ptx::smem_a_store_f32((lane_base + pos) * 4, prev_sc);
                                    ptx::smem_b_store_u32((lane_base + pos) * 4, prev_id);
                                }
                                pos -= 1;
                            } else {
                                break;
                            }
                        }
                        unsafe {
                            ptx::smem_a_store_f32((lane_base + pos) * 4, score);
                            ptx::smem_b_store_u32((lane_base + pos) * 4, idx);
                        }
                        local_cnt += 1;
                    } else {
                        let tail_sc = unsafe { ptx::smem_a_load_f32((lane_base + 23) * 4) };
                        if score > tail_sc {
                            let mut pos = 23u32;
                            while pos > 0 {
                                let prev_sc = unsafe { ptx::smem_a_load_f32((lane_base + pos - 1) * 4) };
                                if score > prev_sc {
                                    let prev_id = unsafe { ptx::smem_b_load_u32((lane_base + pos - 1) * 4) };
                                    unsafe {
                                        ptx::smem_a_store_f32((lane_base + pos) * 4, prev_sc);
                                        ptx::smem_b_store_u32((lane_base + pos) * 4, prev_id);
                                    }
                                    pos -= 1;
                                } else {
                                    break;
                                }
                            }
                            unsafe {
                                ptx::smem_a_store_f32((lane_base + pos) * 4, score);
                                ptx::smem_b_store_u32((lane_base + pos) * 4, idx);
                            }
                        }
                    }
                }
            }
            idx += 32;
        }
        unsafe {
            ptx::smem_b_store_u32((900 + lane) * 4, local_cnt);
            ptx::bar_sync_0();
        }

        // Merge top-`max_k` `(score, flat_id)` entirely in on-chip shared memory (`smem[768..868]`)
        // to avoid any uncached SysMem round-trips on `dets_base`!
        let max_k_u32 = max_k as u32;
        if lane == 0 {
            let mut count = 0u32;
            let mut l = 0u32;
            while l < 32 {
                let l_cnt = unsafe { ptx::smem_b_load_u32((900 + l) * 4) };
                let mut p = 0u32;
                while p < l_cnt {
                    let score = unsafe { ptx::smem_a_load_f32((l * 24 + p) * 4) };
                    let flat_id = unsafe { ptx::smem_b_load_u32((l * 24 + p) * 4) };

                    let should_insert = if count < max_k_u32 {
                        true
                    } else {
                        let last_sc = unsafe { ptx::smem_a_load_f32((768 + max_k_u32 - 1) * 4) };
                        let last_id = unsafe { ptx::smem_b_load_u32((768 + max_k_u32 - 1) * 4) };
                        score > last_sc || (score == last_sc && flat_id < last_id)
                    };

                    if should_insert {
                        let start_pos = if count < max_k_u32 {
                            let cur = count;
                            count += 1;
                            cur
                        } else {
                            max_k_u32 - 1
                        };
                        let mut pos = start_pos;
                        while pos > 0 {
                            let prev_sc = unsafe { ptx::smem_a_load_f32((768 + pos - 1) * 4) };
                            let prev_id = unsafe { ptx::smem_b_load_u32((768 + pos - 1) * 4) };
                            if score > prev_sc || (score == prev_sc && flat_id < prev_id) {
                                unsafe {
                                    ptx::smem_a_store_f32((768 + pos) * 4, prev_sc);
                                    ptx::smem_b_store_u32((768 + pos) * 4, prev_id);
                                }
                                pos -= 1;
                            } else {
                                break;
                            }
                        }
                        unsafe {
                            ptx::smem_a_store_f32((768 + pos) * 4, score);
                            ptx::smem_b_store_u32((768 + pos) * 4, flat_id);
                        }
                    }
                    p += 1;
                }
                l += 1;
            }
            unsafe { ptx::smem_b_store_u32(960 * 4, count) };
        }
        unsafe { ptx::bar_sync_0() };

        // All 32 lanes decode boxes and emit `TopKDetection` once to unified output memory
        let final_cnt = unsafe { ptx::smem_b_load_u32(960 * 4) };
        let mut rank = lane;
        while rank < max_k_u32 {
            if rank < final_cnt {
                let score = unsafe { ptx::smem_a_load_f32((768 + rank) * 4) };
                let flat_id = unsafe { ptx::smem_b_load_u32((768 + rank) * 4) };
                let q = unsafe { ptx::div_u32(flat_id, params.num_classes) };
                let c = unsafe { ptx::rem_u32(flat_id, params.num_classes) };
                let box_addr = params.box_logits_va + (q as u64) * 16;
                let (cx, cy, w, h) = if params.bbox_reparam != 0 && params.refpoints_va != 0 {
                    let ref_addr = params.refpoints_va + (q as u64) * 16;
                    let dx = unsafe { ptx::ldg_f32(box_addr) };
                    let dy = unsafe { ptx::ldg_f32(box_addr + 4) };
                    let dw = unsafe { ptx::ldg_f32(box_addr + 8) };
                    let dh = unsafe { ptx::ldg_f32(box_addr + 12) };
                    let rcx = unsafe { ptx::ldg_f32(ref_addr) };
                    let rcy = unsafe { ptx::ldg_f32(ref_addr + 4) };
                    let rw = unsafe { ptx::ldg_f32(ref_addr + 8) };
                    let rh = unsafe { ptx::ldg_f32(ref_addr + 12) };
                    (
                        unsafe { ptx::fma_f32(dx, rw, rcx) },
                        unsafe { ptx::fma_f32(dy, rh, rcy) },
                        unsafe { ptx::exp_f32(dw) } * rw,
                        unsafe { ptx::exp_f32(dh) } * rh,
                    )
                } else {
                    (
                        unsafe { ptx::sigmoid_f32(ptx::ldg_f32(box_addr)) },
                        unsafe { ptx::sigmoid_f32(ptx::ldg_f32(box_addr + 4)) },
                        unsafe { ptx::sigmoid_f32(ptx::ldg_f32(box_addr + 8)) },
                        unsafe { ptx::sigmoid_f32(ptx::ldg_f32(box_addr + 12)) },
                    )
                };
                unsafe {
                    *dets_base.add(rank as usize) = TopKDetection {
                        score,
                        class_id: c,
                        query_id: q,
                        flags: 1,
                        cx,
                        cy,
                        w,
                        h,
                    };
                }
            } else {
                unsafe { *dets_base.add(rank as usize) = TopKDetection::default() };
            }
            rank += 32;
        }
        unsafe { ptx::bar_sync_0() };
        if lane == 0 {
            unsafe {
                ptx::stg_u32(params.output_page_va + 8, final_cnt);
                ptx::stg_u32(params.output_page_va, TOPK_OUTPUT_MAGIC);
                ptx::stg_release_sys_u32(params.output_page_va + 4, params.frame_seq);
            }
        }
        return;
    }

    let tid = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    if tid != 0 {
        return;
    }

    // Compare in raw logit space before sigmoid when threshold in (0, 1) to skip 99.9% of SFU calls!
    let mut count = 0usize;
    let mut q = 0u32;
    while q < params.num_queries {
        let mut c = 0u32;
        while c < params.num_classes {
            let logit_addr = params.class_logits_va + ((q * params.num_classes + c) as u64) * 4;
            let score = unsafe { ptx::sigmoid_f32(ptx::ldg_f32(logit_addr)) };
            if score > params.score_threshold && max_k > 0 {
                let box_addr = params.box_logits_va + (q as u64) * 16;
                let (cx, cy, w, h) = if params.bbox_reparam != 0 && params.refpoints_va != 0 {
                    let ref_addr = params.refpoints_va + (q as u64) * 16;
                    let dx = unsafe { ptx::ldg_f32(box_addr) };
                    let dy = unsafe { ptx::ldg_f32(box_addr + 4) };
                    let dw = unsafe { ptx::ldg_f32(box_addr + 8) };
                    let dh = unsafe { ptx::ldg_f32(box_addr + 12) };
                    let rcx = unsafe { ptx::ldg_f32(ref_addr) };
                    let rcy = unsafe { ptx::ldg_f32(ref_addr + 4) };
                    let rw = unsafe { ptx::ldg_f32(ref_addr + 8) };
                    let rh = unsafe { ptx::ldg_f32(ref_addr + 12) };
                    (
                        unsafe { ptx::fma_f32(dx, rw, rcx) },
                        unsafe { ptx::fma_f32(dy, rh, rcy) },
                        unsafe { ptx::exp_f32(dw) } * rw,
                        unsafe { ptx::exp_f32(dh) } * rh,
                    )
                } else {
                    (
                        unsafe { ptx::sigmoid_f32(ptx::ldg_f32(box_addr)) },
                        unsafe { ptx::sigmoid_f32(ptx::ldg_f32(box_addr + 4)) },
                        unsafe { ptx::sigmoid_f32(ptx::ldg_f32(box_addr + 8)) },
                        unsafe { ptx::sigmoid_f32(ptx::ldg_f32(box_addr + 12)) },
                    )
                };

                let cand = TopKDetection {
                    score,
                    class_id: c,
                    query_id: q,
                    flags: 1,
                    cx,
                    cy,
                    w,
                    h,
                };

                if count < max_k {
                    let mut pos = count;
                    while pos > 0 {
                        let prev = unsafe { *dets_base.add(pos - 1) };
                        if cand.score > prev.score {
                            unsafe { *dets_base.add(pos) = prev };
                            pos -= 1;
                        } else {
                            break;
                        }
                    }
                    unsafe { *dets_base.add(pos) = cand };
                    count += 1;
                } else {
                    let last = unsafe { *dets_base.add(max_k - 1) };
                    if cand.score > last.score {
                        let mut pos = max_k - 1;
                        while pos > 0 {
                            let prev = unsafe { *dets_base.add(pos - 1) };
                            if cand.score > prev.score {
                                unsafe { *dets_base.add(pos) = prev };
                                pos -= 1;
                            } else {
                                break;
                            }
                        }
                        unsafe { *dets_base.add(pos) = cand };
                    }
                }
            }
            c += 1;
        }
        q += 1;
    }

    let mut z = count;
    while z < max_k {
        unsafe { *dets_base.add(z) = TopKDetection::default() };
        z += 1;
    }

    unsafe {
        ptx::stg_u32(params.output_page_va + 8, count as u32);
        ptx::stg_u32(params.output_page_va, TOPK_OUTPUT_MAGIC);
        ptx::stg_release_sys_u32(params.output_page_va + 4, params.frame_seq);
    }
}

// ============================================================================
// Kernel 15: Bilinear 2D Feature Upsampling (`align_corners=False`, NHWC, LDG.128/STG.128)
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn bilinear_upsample_nhwc_kernel(params: BilinearUpsampleNhwcParams) {
    if params.src_h == 0 || params.src_w == 0 || params.dst_h == 0 || params.dst_w == 0 || params.channels == 0 {
        return;
    }

    let inv_dst_h = unsafe { ptx::rcp_f32(params.dst_h as f32) };
    let inv_dst_w = unsafe { ptx::rcp_f32(params.dst_w as f32) };
    let max_sy = (params.src_h - 1) as f32;
    let max_sx = (params.src_w - 1) as f32;

    if (params.channels & 3) == 0 && ((params.src_va | params.dst_va) & 15) == 0 {
        let c_vec = params.channels >> 2;
        let total_vecs = params.dst_h * params.dst_w * c_vec;
        let vec_idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
        if vec_idx >= total_vecs {
            return;
        }

        let pix = unsafe { ptx::div_u32(vec_idx, c_vec) };
        let c = unsafe { ptx::rem_u32(vec_idx, c_vec) } * 4;
        let dy = unsafe { ptx::div_u32(pix, params.dst_w) };
        let dx = unsafe { ptx::rem_u32(pix, params.dst_w) };

        let fy = (((dy as f32) + 0.5) * (params.src_h as f32) * inv_dst_h - 0.5).clamp(0.0, max_sy);
        let fx = (((dx as f32) + 0.5) * (params.src_w as f32) * inv_dst_w - 0.5).clamp(0.0, max_sx);

        let y0 = fy as u32;
        let y1 = if y0 + 1 < params.src_h { y0 + 1 } else { y0 };
        let x0 = fx as u32;
        let x1 = if x0 + 1 < params.src_w { x0 + 1 } else { x0 };

        let ly = fy - (y0 as f32);
        let hy = 1.0 - ly;
        let lx = fx - (x0 as f32);
        let hx = 1.0 - lx;

        let w00 = hy * hx;
        let w01 = hy * lx;
        let w10 = ly * hx;
        let w11 = ly * lx;

        let ch = params.channels;
        let sw = params.src_w;
        let v00 = unsafe { ptx::ldg_v4_f32(params.src_va + (((y0 * sw + x0) * ch + c) as u64) * 4) };
        let v01 = unsafe { ptx::ldg_v4_f32(params.src_va + (((y0 * sw + x1) * ch + c) as u64) * 4) };
        let v10 = unsafe { ptx::ldg_v4_f32(params.src_va + (((y1 * sw + x0) * ch + c) as u64) * 4) };
        let v11 = unsafe { ptx::ldg_v4_f32(params.src_va + (((y1 * sw + x1) * ch + c) as u64) * 4) };

        macro_rules! bilerp1 {
            ($a:expr, $b:expr, $c:expr, $d:expr) => {{
                let mut acc = $a * w00;
                acc = unsafe { ptx::fma_f32($b, w01, acc) };
                acc = unsafe { ptx::fma_f32($c, w10, acc) };
                unsafe { ptx::fma_f32($d, w11, acc) }
            }};
        }

        let out = (
            bilerp1!(v00.0, v01.0, v10.0, v11.0),
            bilerp1!(v00.1, v01.1, v10.1, v11.1),
            bilerp1!(v00.2, v01.2, v10.2, v11.2),
            bilerp1!(v00.3, v01.3, v10.3, v11.3),
        );
        unsafe { ptx::stg_v4_f32(params.dst_va + (vec_idx as u64) * 16, out) };
        return;
    }

    let total = params.dst_h * params.dst_w * params.channels;
    let idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    if idx >= total {
        return;
    }
    let pix = unsafe { ptx::div_u32(idx, params.channels) };
    let c = unsafe { ptx::rem_u32(idx, params.channels) };
    let dy = unsafe { ptx::div_u32(pix, params.dst_w) };
    let dx = unsafe { ptx::rem_u32(pix, params.dst_w) };

    let fy = (((dy as f32) + 0.5) * (params.src_h as f32) * inv_dst_h - 0.5).clamp(0.0, max_sy);
    let fx = (((dx as f32) + 0.5) * (params.src_w as f32) * inv_dst_w - 0.5).clamp(0.0, max_sx);
    let y0 = fy as u32;
    let y1 = if y0 + 1 < params.src_h { y0 + 1 } else { y0 };
    let x0 = fx as u32;
    let x1 = if x0 + 1 < params.src_w { x0 + 1 } else { x0 };
    let ly = fy - (y0 as f32);
    let hy = 1.0 - ly;
    let lx = fx - (x0 as f32);
    let hx = 1.0 - lx;

    let ch = params.channels;
    let sw = params.src_w;
    let s00 = unsafe { ptx::ldg_f32(params.src_va + (((y0 * sw + x0) * ch + c) as u64) * 4) };
    let s01 = unsafe { ptx::ldg_f32(params.src_va + (((y0 * sw + x1) * ch + c) as u64) * 4) };
    let s10 = unsafe { ptx::ldg_f32(params.src_va + (((y1 * sw + x0) * ch + c) as u64) * 4) };
    let s11 = unsafe { ptx::ldg_f32(params.src_va + (((y1 * sw + x1) * ch + c) as u64) * 4) };
    let val = (s00 * hx + s01 * lx) * hy + (s10 * hx + s11 * lx) * ly;
    unsafe { ptx::stg_f32(params.dst_va + (idx as u64) * 4, val) };
}

// ============================================================================
// Kernel 16: Depthwise `3x3` (`stride=1, pad=1, groups=C`) NHWC Conv2d + Bias
//            Weight layout: `[3, 3, channels]` (`LDG.128` coalesced vector loads).
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn depthwise_conv3x3_nhwc_kernel(
    params: DepthwiseConv3x3NhwcParams,
) {
    if params.h == 0 || params.w == 0 || params.channels == 0 {
        return;
    }

    let h_i = params.h as i32;
    let w_i = params.w as i32;

    if (params.channels & 3) == 0
        && ((params.input_va | params.weight_va | params.output_va) & 15) == 0
        && (params.bias_va == 0 || (params.bias_va & 15) == 0)
    {
        let c_vec = params.channels >> 2;
        let total_vecs = params.h * params.w * c_vec;
        let vec_idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
        if vec_idx >= total_vecs {
            return;
        }

        let pix = unsafe { ptx::div_u32(vec_idx, c_vec) };
        let c = unsafe { ptx::rem_u32(vec_idx, c_vec) } * 4;
        let y = unsafe { ptx::div_u32(pix, params.w) } as i32;
        let x = unsafe { ptx::rem_u32(pix, params.w) } as i32;

        let (mut acc0, mut acc1, mut acc2, mut acc3) = if params.bias_va != 0 {
            unsafe { ptx::ldg_v4_f32(params.bias_va + (c as u64) * 4) }
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        let mut ky = 0i32;
        while ky < 3 {
            let iy = y + ky - 1;
            if iy >= 0 && iy < h_i {
                let mut kx = 0i32;
                while kx < 3 {
                    let ix = x + kx - 1;
                    if ix >= 0 && ix < w_i {
                        let tap = (ky * 3 + kx) as u32;
                        let in_addr = params.input_va
                            + ((((iy as u32) * params.w + (ix as u32)) * params.channels + c)
                                as u64)
                                * 4;
                        let w_addr =
                            params.weight_va + ((tap * params.channels + c) as u64) * 4;
                        let iv = unsafe { ptx::ldg_v4_f32(in_addr) };
                        let wv = unsafe { ptx::ldg_v4_f32(w_addr) };
                        acc0 = unsafe { ptx::fma_f32(iv.0, wv.0, acc0) };
                        acc1 = unsafe { ptx::fma_f32(iv.1, wv.1, acc1) };
                        acc2 = unsafe { ptx::fma_f32(iv.2, wv.2, acc2) };
                        acc3 = unsafe { ptx::fma_f32(iv.3, wv.3, acc3) };
                    }
                    kx += 1;
                }
            }
            ky += 1;
        }

        unsafe { ptx::stg_v4_f32(params.output_va + (vec_idx as u64) * 16, (acc0, acc1, acc2, acc3)) };
        return;
    }

    let total = params.h * params.w * params.channels;
    let idx = unsafe { ptx::ctaid_x() * ptx::ntid_x() + ptx::tid_x() };
    if idx >= total {
        return;
    }
    let pix = unsafe { ptx::div_u32(idx, params.channels) };
    let c = unsafe { ptx::rem_u32(idx, params.channels) };
    let y = unsafe { ptx::div_u32(pix, params.w) } as i32;
    let x = unsafe { ptx::rem_u32(pix, params.w) } as i32;

    let mut acc = if params.bias_va != 0 {
        unsafe { ptx::ldg_f32(params.bias_va + (c as u64) * 4) }
    } else {
        0.0
    };
    let mut ky = 0i32;
    while ky < 3 {
        let iy = y + ky - 1;
        if iy >= 0 && iy < h_i {
            let mut kx = 0i32;
            while kx < 3 {
                let ix = x + kx - 1;
                if ix >= 0 && ix < w_i {
                    let tap = (ky * 3 + kx) as u32;
                    let iv = unsafe {
                        ptx::ldg_f32(
                            params.input_va
                                + ((((iy as u32) * params.w + (ix as u32)) * params.channels + c)
                                    as u64)
                                    * 4,
                        )
                    };
                    let wv = unsafe {
                        ptx::ldg_f32(params.weight_va + ((tap * params.channels + c) as u64) * 4)
                    };
                    acc = unsafe { ptx::fma_f32(iv, wv, acc) };
                }
                kx += 1;
            }
        }
        ky += 1;
    }
    unsafe { ptx::stg_f32(params.output_va + (idx as u64) * 4, acc) };
}

// ============================================================================
// Kernel 17: Shared-Memory 64x64 Tiled Segmentation Mask Contraction + Scalar Bias
//            `out[q, hw] = sum_c query[q, c] * spatial[hw, c] + *bias_va`
//            Fast path: `blockDim = (16, 16)` (`4x4 = 16` FP32 accumulators/thread).
// ============================================================================
#[cfg(target_arch = "nvptx64")]
#[unsafe(no_mangle)]
pub unsafe extern "ptx-kernel" fn seg_mask_logits_kernel(params: SegMaskLogitsParams) {
    let m = params.num_queries;
    let n = params.spatial_tokens;
    let k = params.interaction_dim;
    if m == 0 || n == 0 || k == 0 {
        return;
    }

    let bx = unsafe { ptx::ntid_x() };
    let by = unsafe { ptx::ntid_y() };
    let scalar_bias = if params.bias_va != 0 {
        unsafe { ptx::ldg_f32(params.bias_va) }
    } else {
        0.0
    };

    if bx == 16 && by == 16 {
        let tx = unsafe { ptx::tid_x() }; // 0..15
        let ty = unsafe { ptx::tid_y() }; // 0..15
        let tid = ty * 16 + tx; // 0..255

        let tile_m_base = unsafe { ptx::ctaid_y() } * 64;
        let tile_n_base = unsafe { ptx::ctaid_x() } * 64;

        let load_row = tid >> 2; // 0..63
        let load_k_off = (tid & 3) * 4; // 0, 4, 8, 12
        let a_global_row = tile_m_base + load_row;
        let b_global_row = tile_n_base + load_row;
        let can_vec4 = (k & 3) == 0 && ((params.query_va | params.spatial_va) & 15) == 0;

        let (mut acc00, mut acc01, mut acc02, mut acc03) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut acc10, mut acc11, mut acc12, mut acc13) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut acc20, mut acc21, mut acc22, mut acc23) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let (mut acc30, mut acc31, mut acc32, mut acc33) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let m_byte_off = ty * 16;
        let n_byte_off = tx * 16;

        let mut k_tile = 0u32;
        while k_tile < k {
            let gk = k_tile + load_k_off;
            if can_vec4 {
                let (a0, a1, a2, a3) = if a_global_row < m && gk < k {
                    unsafe { ptx::ldg_v4_f32(params.query_va + ((a_global_row * k + gk) as u64) * 4) }
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };
                let (b0, b1, b2, b3) = if b_global_row < n && gk < k {
                    unsafe { ptx::ldg_v4_f32(params.spatial_va + ((b_global_row * k + gk) as u64) * 4) }
                } else {
                    (0.0, 0.0, 0.0, 0.0)
                };
                let k_smem0 = (load_k_off * 68 + load_row) * 4;
                unsafe {
                    ptx::smem_a_store_f32(k_smem0, a0);
                    ptx::smem_a_store_f32(k_smem0 + 272, a1);
                    ptx::smem_a_store_f32(k_smem0 + 544, a2);
                    ptx::smem_a_store_f32(k_smem0 + 816, a3);
                    ptx::smem_b_store_f32(k_smem0, b0);
                    ptx::smem_b_store_f32(k_smem0 + 272, b1);
                    ptx::smem_b_store_f32(k_smem0 + 544, b2);
                    ptx::smem_b_store_f32(k_smem0 + 816, b3);
                }
            } else {
                let mut j = 0u32;
                while j < 4 {
                    let kk = gk + j;
                    let a_val = if a_global_row < m && kk < k {
                        unsafe { ptx::ldg_f32(params.query_va + ((a_global_row * k + kk) as u64) * 4) }
                    } else {
                        0.0
                    };
                    let b_val = if b_global_row < n && kk < k {
                        unsafe { ptx::ldg_f32(params.spatial_va + ((b_global_row * k + kk) as u64) * 4) }
                    } else {
                        0.0
                    };
                    let dst_off = ((load_k_off + j) * 68 + load_row) * 4;
                    unsafe {
                        ptx::smem_a_store_f32(dst_off, a_val);
                        ptx::smem_b_store_f32(dst_off, b_val);
                    }
                    j += 1;
                }
            }

            unsafe { ptx::bar_sync_0() };

            macro_rules! mask_step {
                ($t:expr) => {{
                    let row_off: u32 = ($t * 272) + m_byte_off;
                    let col_off: u32 = ($t * 272) + n_byte_off;
                    let (a0, a1, a2, a3) = unsafe { ptx::smem_a_load_v4(row_off) };
                    let (b0, b1, b2, b3) = unsafe { ptx::smem_b_load_v4(col_off) };
                    acc00 = unsafe { ptx::fma_f32(a0, b0, acc00) };
                    acc01 = unsafe { ptx::fma_f32(a0, b1, acc01) };
                    acc02 = unsafe { ptx::fma_f32(a0, b2, acc02) };
                    acc03 = unsafe { ptx::fma_f32(a0, b3, acc03) };
                    acc10 = unsafe { ptx::fma_f32(a1, b0, acc10) };
                    acc11 = unsafe { ptx::fma_f32(a1, b1, acc11) };
                    acc12 = unsafe { ptx::fma_f32(a1, b2, acc12) };
                    acc13 = unsafe { ptx::fma_f32(a1, b3, acc13) };
                    acc20 = unsafe { ptx::fma_f32(a2, b0, acc20) };
                    acc21 = unsafe { ptx::fma_f32(a2, b1, acc21) };
                    acc22 = unsafe { ptx::fma_f32(a2, b2, acc22) };
                    acc23 = unsafe { ptx::fma_f32(a2, b3, acc23) };
                    acc30 = unsafe { ptx::fma_f32(a3, b0, acc30) };
                    acc31 = unsafe { ptx::fma_f32(a3, b1, acc31) };
                    acc32 = unsafe { ptx::fma_f32(a3, b2, acc32) };
                    acc33 = unsafe { ptx::fma_f32(a3, b3, acc33) };
                }};
            }

            mask_step!(0);
            mask_step!(1);
            mask_step!(2);
            mask_step!(3);
            mask_step!(4);
            mask_step!(5);
            mask_step!(6);
            mask_step!(7);
            mask_step!(8);
            mask_step!(9);
            mask_step!(10);
            mask_step!(11);
            mask_step!(12);
            mask_step!(13);
            mask_step!(14);
            mask_step!(15);

            unsafe { ptx::bar_sync_0() };
            k_tile += 16;
        }

        let row_base = tile_m_base + ty * 4;
        let col_base = tile_n_base + tx * 4;
        let can_vec_out = col_base + 3 < n && (n & 3) == 0 && (params.out_va & 15) == 0;
        if can_vec_out {
            macro_rules! store_mask_v4 {
                ($r_off:expr, $v0:expr, $v1:expr, $v2:expr, $v3:expr) => {{
                    let row = row_base + $r_off;
                    if row < m {
                        unsafe {
                            ptx::stg_v4_f32(
                                params.out_va + ((row * n + col_base) as u64) * 4,
                                (
                                    $v0 + scalar_bias,
                                    $v1 + scalar_bias,
                                    $v2 + scalar_bias,
                                    $v3 + scalar_bias,
                                ),
                            );
                        }
                    }
                }};
            }
            store_mask_v4!(0, acc00, acc01, acc02, acc03);
            store_mask_v4!(1, acc10, acc11, acc12, acc13);
            store_mask_v4!(2, acc20, acc21, acc22, acc23);
            store_mask_v4!(3, acc30, acc31, acc32, acc33);
            return;
        }

        macro_rules! store_mask_cell {
            ($r_off:expr, $c_off:expr, $acc:expr) => {{
                let row = row_base + $r_off;
                let col = col_base + $c_off;
                if row < m && col < n {
                    unsafe {
                        ptx::stg_f32(params.out_va + ((row * n + col) as u64) * 4, $acc + scalar_bias);
                    }
                }
            }};
        }
        store_mask_cell!(0, 0, acc00);
        store_mask_cell!(0, 1, acc01);
        store_mask_cell!(0, 2, acc02);
        store_mask_cell!(0, 3, acc03);
        store_mask_cell!(1, 0, acc10);
        store_mask_cell!(1, 1, acc11);
        store_mask_cell!(1, 2, acc12);
        store_mask_cell!(1, 3, acc13);
        store_mask_cell!(2, 0, acc20);
        store_mask_cell!(2, 1, acc21);
        store_mask_cell!(2, 2, acc22);
        store_mask_cell!(2, 3, acc23);
        store_mask_cell!(3, 0, acc30);
        store_mask_cell!(3, 1, acc31);
        store_mask_cell!(3, 2, acc32);
        store_mask_cell!(3, 3, acc33);
        return;
    }

    let col = unsafe { ptx::ctaid_x() * bx + ptx::tid_x() };
    let row = unsafe { ptx::ctaid_y() * by + ptx::tid_y() };
    if row >= m || col >= n {
        return;
    }
    let a_row = params.query_va + ((row * k) as u64) * 4;
    let b_row = params.spatial_va + ((col * k) as u64) * 4;
    let mut acc = scalar_bias;
    let mut kk = 0u32;
    while kk < k {
        let off = (kk as u64) * 4;
        acc = unsafe { ptx::fma_f32(ptx::ldg_f32(a_row + off), ptx::ldg_f32(b_row + off), acc) };
        kk += 1;
    }
    unsafe { ptx::stg_f32(params.out_va + ((row * n + col) as u64) * 4, acc) };
}
