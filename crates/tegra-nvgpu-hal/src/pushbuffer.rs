//! Static NVIDIA GPFIFO & Pushbuffer Command Stream Compiler.
//!
//! Compiles an entire multi-kernel inference graph (e.g., all stages of RF-DETR)
//! into **one static Pushbuffer** so that steady-state per-frame execution requires
//! only **1 hardware kickoff / doorbell** and **0 CPU round-trips** between layers.

use crate::qmd::CLASS_MAXWELL_COMPUTE_B;

/// NVIDIA FIFO Increasing Method Header: `(1 << 29) | (count << 16) | (subch << 13) | (method_byte >> 2)`
#[inline]
pub const fn method_inc(subch: u32, method_byte: u32, count: u32) -> u32 {
    0x2000_0000 | ((count & 0x1fff) << 16) | ((subch & 0x7) << 13) | ((method_byte >> 2) & 0xfff)
}

/// NVIDIA FIFO Non-Increasing Method Header (`LOAD_INLINE_DATA` streaming): `(3 << 29) | ...`
#[inline]
pub const fn method_noninc(subch: u32, method_byte: u32, count: u32) -> u32 {
    0x6000_0000 | ((count & 0x1fff) << 16) | ((subch & 0x7) << 13) | ((method_byte >> 2) & 0xfff)
}

/// Hardware 8-byte GPFIFO ring entry pointing to a Pushbuffer segment at `pb_gpu_va`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GpFifoEntry {
    pub entry0: u32,
    pub entry1: u32,
}

impl GpFifoEntry {
    /// Encode a main-level (`1 << 9`) hardware GPFIFO entry for `word_count` 32-bit words.
    pub const fn new(pb_gpu_va: u64, word_count: u32) -> Self {
        assert!((pb_gpu_va & 3) == 0, "pushbuffer GPU VA must be 4-byte aligned");
        Self {
            entry0: (pb_gpu_va as u32) & !3u32,
            entry1: (((pb_gpu_va >> 32) as u32) & 0xff)
                | (1 << 9)
                | ((word_count & 0x1f_ffff) << 10),
        }
    }
}

/// Builder for deterministic GPU command pushbuffers (`subchannel 0` = Host GPFIFO, `subchannel 1` = Compute).
#[derive(Clone, Debug, Default)]
pub struct PushbufferBuilder {
    words: Vec<u32>,
}

impl PushbufferBuilder {
    pub fn with_capacity(cap_words: usize) -> Self {
        Self {
            words: Vec::with_capacity(cap_words),
        }
    }

    pub fn words(&self) -> &[u32] {
        &self.words
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.words.as_ptr() as *const u8, self.words.len() * 4) }
    }

    pub fn word_len(&self) -> u32 {
        self.words.len() as u32
    }

    #[inline]
    pub fn push_inc1(&mut self, subch: u32, method_byte: u32, arg: u32) {
        self.words.push(method_inc(subch, method_byte, 1));
        self.words.push(arg);
    }

    #[inline]
    pub fn push_inc_slice(&mut self, subch: u32, method_byte: u32, args: &[u32]) {
        self.words.push(method_inc(subch, method_byte, args.len() as u32));
        self.words.extend_from_slice(args);
    }

    /// Emit 1-time `MAXWELL_COMPUTE_B (0xB1C0)` channel initialization sequence
    /// using exact hardware method offsets (`engine_compute.def` / `clb1c0.h`).
    pub fn emit_compute_channel_init_sm53(
        &mut self,
        spa_version: u32,
        program_region_base_va: u64,
        local_mem_scratch_va: u64,
        scratch_bytes_per_sm: u32,
        tex_pool_dummy_va: u64,
        init_sem_va: u64,
        init_sem_payload: u32,
    ) {
        // Bind MAXWELL_COMPUTE_B (0xB1C0) onto Subchannel 1 (method 0x0000)
        self.push_inc1(1, 0x0000, CLASS_MAXWELL_COMPUTE_B);
        // WaitForIdle (0x044 * 4 = 0x0110)
        self.push_inc1(1, 0x0110, 0x0000_0000);

        // SetShaderExceptions (0x54A * 4 = 0x1528) -> 0
        self.push_inc1(1, 0x1528, 0x0000_0000);
        // SetBindlessTexture (0x982 * 4 = 0x2608) -> c[0x0]
        self.push_inc1(1, 0x2608, 0x0000_0000);

        // SetShaderLocalMemoryWindow (0x1DF * 4 = 0x077C) & SetShaderSharedMemoryWindow (0x085 * 4 = 0x0214)
        // Placed in low 32-bit apertures (0x0100_0000 / 0x0300_0000), disjoint from our >= 4GiB SMMU globals.
        self.push_inc1(1, 0x077c, 0x0100_0000);
        self.push_inc1(1, 0x0214, 0x0300_0000);

        // SetProgramRegionA/B (0x582 * 4 = 0x1608..0x160C) -> bare SASS base VA (0x0e_0000_0000)
        self.push_inc_slice(
            1,
            0x1608,
            &[
                (program_region_base_va >> 32) as u32,
                program_region_base_va as u32,
            ],
        );

        // SetSpaVersion (0x0C4 * 4 = 0x0310) -> 0x0503 (SM 5.3)
        self.push_inc1(1, 0x0310, spa_version);

        // SetShaderLocalMemoryA/B (0x1E4 * 4 = 0x0790..0x0794) & NonThrottled/Throttled limits (0x0B9 * 4 = 0x02E4..0x02F8)
        let aligned_per_sm = scratch_bytes_per_sm & !0x7fff;
        self.push_inc_slice(
            1,
            0x0790,
            &[
                (local_mem_scratch_va >> 32) as u32,
                local_mem_scratch_va as u32,
            ],
        );
        self.push_inc_slice(
            1,
            0x02e4,
            &[
                0,
                aligned_per_sm,
                0x0000_0100, // NonThrottled (size_hi, size_lo, max_sm_count)
                0,
                aligned_per_sm,
                0x0000_0100, // Throttled
            ],
        );

        // Dummy texture sampler & header pools (0x557 * 4 = 0x155C, 0x55D * 4 = 0x1574)
        self.push_inc_slice(
            1,
            0x155c,
            &[
                (tex_pool_dummy_va >> 32) as u32,
                tex_pool_dummy_va as u32,
                0x0000_0000,
            ],
        );
        self.push_inc_slice(
            1,
            0x1574,
            &[
                (tex_pool_dummy_va >> 32) as u32,
                tex_pool_dummy_va as u32,
                0x0000_0000,
            ],
        );

        // InvalidateShaderCaches (0x087 * 4 = 0x021C): Instruction (bit 0) | Data (bit 4) | Constant (bit 12)
        self.emit_invalidate_shader_caches(0x0000_1011);
        self.emit_report_semaphore_release(init_sem_va, init_sem_payload);
    }

    /// Invalidate SM instruction / data / constant caches (`0x087 * 4 = 0x021C`).
    /// Flags: `0x0001` = Instruction, `0x0004` = FlushData, `0x0010` = Data, `0x1000` = Constant.
    pub fn emit_invalidate_shader_caches(&mut self, flags: u32) {
        self.push_inc1(1, 0x021c, flags);
    }

    /// Inline-to-Memory (`I2M`) DMA write directly from the Pushbuffer into GPU VA
    /// (optional convenience for dynamic 4-byte semaphore resets or small patches).
    pub fn emit_inline_write(&mut self, dst_gpu_va: u64, payload_words: &[u32], sysmembar: bool) {
        assert!(!payload_words.is_empty() && payload_words.len() <= 0x1000);
        let byte_len = (payload_words.len() * 4) as u32;
        // OFFSET_OUT_UPPER (0x0188), OFFSET_OUT (0x018c)
        self.push_inc_slice(1, 0x0188, &[(dst_gpu_va >> 32) as u32, dst_gpu_va as u32]);
        // LINE_LENGTH_IN (0x0180), LINE_COUNT (0x0184)
        self.push_inc_slice(1, 0x0180, &[byte_len, 1]);
        // LAUNCH_DMA (0x01b0): 0x11 = with sysmembar (needed before PCAS QMD fetch), 0x41 = fast
        self.push_inc1(1, 0x01b0, if sysmembar { 0x0000_0011 } else { 0x0000_0041 });
        // LOAD_INLINE_DATA (0x01b4) non-incrementing
        self.words.push(method_noninc(1, 0x01b4, payload_words.len() as u32));
        self.words.extend_from_slice(payload_words);
    }

    /// Launch a 256-byte aligned QMD descriptor via `SEND_PCAS_A (0x02b4)` + `SEND_SIGNALING_PCAS_B (0x02bc)`.
    pub fn emit_launch_qmd(&mut self, qmd_gpu_va: u64) {
        assert_eq!(qmd_gpu_va & 0xff, 0, "QMD GPU VA must be 256-byte aligned");
        // SEND_PCAS_A = qmd_gpu_va >> 8
        self.push_inc1(1, 0x02b4, (qmd_gpu_va >> 8) as u32);
        // SEND_SIGNALING_PCAS_B = 0x3 (INVALIDATE_COPY_SCHEDULE)
        self.push_inc1(1, 0x02bc, 0x0000_0003);
    }

    /// GPU-internal hardware barrier (`Host PFIFO SEMAPHORE_ACQUIRE`, subch 0, method `0x0010`):
    /// Stalls the GPU command processor in silicon until the preceding QMD's `RELEASE0`
    /// writes `expected_payload` to `sem_gpu_va` — enabling multi-layer RF-DETR execution
    /// inside a **single static Pushbuffer** with zero CPU round-trips!
    pub fn emit_host_semaphore_acquire(&mut self, sem_gpu_va: u64, expected_payload: u32) {
        self.push_inc_slice(
            0,
            0x0010,
            &[
                (sem_gpu_va >> 32) as u32,
                sem_gpu_va as u32,
                expected_payload,
                0x0000_0004, // ACQUIRE / SWITCH_ENABLED
            ],
        );
    }

    /// Compute engine end-of-pushbuffer `REPORT_SEMAPHORE` release (`0x1b00..0x1b0c`).
    pub fn emit_report_semaphore_release(&mut self, sem_gpu_va: u64, payload: u32) {
        self.push_inc_slice(
            1,
            0x1b00,
            &[
                (sem_gpu_va >> 32) as u32,
                sem_gpu_va as u32,
                payload,
                0x1000_0000, // Operation::Release (0) | StructureSize::OneWord (1 << 28)
            ],
        );
    }

    /// Emit 4-word `REPORT_SEMAPHORE` (`StructureSize::FourWords = 0 << 28`) writing
    /// `[payload, 0, ptimer_ns_lo, ptimer_ns_hi]` (16 bytes) for zero-overhead in-silicon profiling.
    pub fn emit_report_timestamp_release(&mut self, sem_gpu_va: u64, payload: u32) {
        assert_eq!(
            sem_gpu_va & 0xf,
            0,
            "4-word PTIMER timestamp semaphore GPU VA must be 16-byte aligned"
        );
        self.push_inc_slice(
            1,
            0x1b00,
            &[
                (sem_gpu_va >> 32) as u32,
                sem_gpu_va as u32,
                payload,
                0x0000_0000, // Operation::Release (0) | StructureSize::FourWords (0 << 28)
            ],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_gpfifo_entry_encoding_matches_gm20b_trace() {
        // From live trace SUBMIT #0: pb_va=0x100150000, words=173 -> e0=0x00150000, e1=0x0002b601
        let entry = GpFifoEntry::new(0x01_0015_0000, 173);
        assert_eq!(entry.entry0, 0x0015_0000);
        assert_eq!(entry.entry1, 0x0002_b601);
    }

    #[test]
    fn verify_pcas_and_semaphore_headers() {
        let mut pb = PushbufferBuilder::with_capacity(16);
        pb.emit_launch_qmd(0x0f_0032_2000);
        assert_eq!(pb.words(), &[0x2001_20ad, 0x0f00_3220, 0x2001_20af, 0x0000_0003]);
    }
}
