//! Static Single-Kickoff Pushbuffer Compiler & Runtime for Official `RF-DETR`.
//!
//! Compiles the entire 180+ operator RF-DETR graph (`RGB Bilinear Resize + Im2Col` ->
//! `Windowed/Global DINOv2 Backbone` -> `P4 C2f MultiScaleProjector` ->
//! `Two-Stage Proposal Top-K & 4D Sine Encoding` -> `Shallow Deformable Decoder` ->
//! `NMS-Free Unified-Memory Top-K Decoder`) into **one static Pushbuffer** executed
//! in **1 single GPFIFO kickoff per frame** with **0 `libcuda.so`** and **0 runtime allocations**.

use crate::coco_labels::coco_class_name;
use crate::golden::{DetectionMatchStat, ProbeDiffStat, PyTorchGoldenBundle, box_iou_xyxy};
use crate::image_io::RgbImage;
use crate::weights::{LoadedFlatWeights, TensorGpuSlice};
#[cfg(test)]
use crate::weights::{f32_to_f16_bits, pack_weight_f16_tiles};
use rfdetr_abi::smmu_map::CBANK0_TOTAL_BYTES;
use rfdetr_abi::{
    Conv3x3NhwcParams, DinoV2FlashAttnParams, DinoV2GemmParams, DinoV2LayerNormParams,
    ElementwiseAddParams, EmbedWinAssembleParams, MAX_TOPK_DETECTIONS, MsDeformCrossAttnParams,
    RgbResizeIm2ColParams, StageUnwindowLnCatParams, TOPK_OUTPUT_MAGIC, TopKDetection,
    TopKOutputPage, TopKPostprocParams, TwoStageRefpointSineParams, TwoStageTopKGatherParams,
};
use rfdetr_sass_pack::{KernelId, kernel_spec};
use std::collections::BTreeMap;
use tegra_nvgpu_hal::{
    BlockDim, CpuCachePolicy, GridDim, MappedGpuBuffer, PushbufferBuilder, QmdLaunchDesc,
    QmdReleaseSemaphore, TegraGpuContext, build_cbank0_sm53, encode_qmd_v01_07,
};

const REPORT_DONE_MAGIC: u32 = 0x5246_4431; // "RFD1"

#[inline]
const fn align256(v: usize) -> usize {
    (v + 255) & !255
}

fn pod_bytes<T: Copy>(val: &T) -> Vec<u8> {
    let slice = unsafe {
        core::slice::from_raw_parts((val as *const T) as *const u8, core::mem::size_of::<T>())
    };
    slice.to_vec()
}

struct PendingQmd {
    kernel: KernelId,
    grid: GridDim,
    block: BlockDim,
    params: Vec<u8>,
}

struct ArenaOffsets {
    im2col: usize,
    patch_proj: usize,
    stem_out: usize,
    enc_hidden: usize,
    enc_mid: usize,
    enc_norm: usize,
    enc_qkv: usize,
    enc_attn_out: usize,
    enc_ffn: usize,
    feat_concat: usize,
    proj_tmp256: usize,
    proj_silu256: usize,
    c2f_cat: usize,
    conv_tmp128_a: usize,
    conv_tmp128_b: usize,
    memory: usize,
    ts_prenorm: usize,
    ts_mem_norm: usize,
    ts_cls_logits: usize,
    ts_selected_mem: usize,
    ts_proposals: usize,
    ts_enc_delta: usize,
    dec_refpoints: usize,
    dec_sine_embed: usize,
    dec_query_pos: usize,
    dec_tgt: usize,
    dec_qpos_in: usize,
    dec_sa_q: usize,
    dec_sa_k: usize,
    dec_sa_v: usize,
    dec_after_sa: usize,
    dec_ca_val: usize,
    dec_ca_offsets: usize,
    dec_ca_logits: usize,
    dec_after_ca: usize,
    dec_ffn: usize,
    dec_tmp_a: usize,
    dec_tmp_b: usize,
    dec_hs_final: usize,
    pred_logits: usize,
    pred_box_delta: usize,
    total_bytes: usize,
}

impl ArenaOffsets {
    fn plan(
        spatial_tokens: usize,
        patch_vec_dim: usize,
        win_tokens_total: usize,
        enc_d: usize,
        enc_ffn_d: usize,
        dec_d: usize,
        dec_ffn_d: usize,
        num_queries: usize,
        num_classes: usize,
        ca_off_dim: usize,
        ca_w_dim: usize,
    ) -> Self {
        let alloc_at = |cur: &mut usize, elems: usize| -> usize {
            let off = *cur;
            *cur = align256(*cur + elems * 4);
            off
        };

        let c2f_half = dec_d / 2;
        let c2f_cat_dim = c2f_half * 5; // [y0, y1, m0, m1, m2]

        // Stage-liveness memory reuse schedule (shrinks Arena from 28.32 MiB -> ~10.18 MiB
        // while keeping all 6 golden layer probe buffers non-clobbered through end of frame!):
        let mut persistent_cur = 0usize;
        let stem_out = alloc_at(&mut persistent_cur, win_tokens_total * enc_d);
        let feat_concat = alloc_at(&mut persistent_cur, spatial_tokens * 4 * enc_d);
        let stage_pool_base = persistent_cur;

        // Stage 1 transient buffers (dead after `stem_out` assembly)
        let mut s1_cur = stage_pool_base;
        let im2col = alloc_at(&mut s1_cur, spatial_tokens * patch_vec_dim);
        let patch_proj = alloc_at(&mut s1_cur, spatial_tokens * enc_d);

        // Stage 2 transient buffers (dead after layer 11 writes `feat_concat`)
        let mut s2_cur = stage_pool_base;
        let enc_hidden = alloc_at(&mut s2_cur, win_tokens_total * enc_d);
        let enc_mid = alloc_at(&mut s2_cur, win_tokens_total * enc_d);
        let enc_norm = alloc_at(&mut s2_cur, win_tokens_total * enc_d);
        let s2_sub_base = s2_cur;
        let mut s2_attn_cur = s2_sub_base;
        let enc_qkv = alloc_at(&mut s2_attn_cur, win_tokens_total * 3 * enc_d);
        let enc_attn_out = alloc_at(&mut s2_attn_cur, win_tokens_total * enc_d);
        let mut s2_mlp_cur = s2_sub_base;
        let enc_ffn = alloc_at(&mut s2_mlp_cur, win_tokens_total * enc_ffn_d);
        let s2_end = s2_attn_cur.max(s2_mlp_cur);

        // Stage 3 output `memory` (persists across Stages 4..6 & golden probe)
        let mut s3_base = stage_pool_base;
        let memory = alloc_at(&mut s3_base, spatial_tokens * dec_d);
        let post_mem_pool = s3_base;

        // Stage 3 transient buffers (dead once `memory` is written)
        let mut s3_cur = post_mem_pool;
        let proj_tmp256 = alloc_at(&mut s3_cur, spatial_tokens * dec_d);
        let proj_silu256 = alloc_at(&mut s3_cur, spatial_tokens * dec_d);
        let c2f_cat = alloc_at(&mut s3_cur, spatial_tokens * c2f_cat_dim);
        let conv_tmp128_a = alloc_at(&mut s3_cur, spatial_tokens * c2f_half);
        let conv_tmp128_b = alloc_at(&mut s3_cur, spatial_tokens * c2f_half);

        // Stages 4..6 shared buffers (`dec_refpoints`, `dec_query_pos`, `dec_tmp_{a,b}`)
        let mut s456_shared = post_mem_pool;
        let dec_refpoints = alloc_at(&mut s456_shared, num_queries * 4);
        let dec_query_pos = alloc_at(&mut s456_shared, num_queries * dec_d);
        let dec_tmp_a = alloc_at(&mut s456_shared, num_queries * dec_d);
        let dec_tmp_b = alloc_at(&mut s456_shared, num_queries * dec_d);
        let post_s4_pool = s456_shared;

        // Stage 4 transient buffers (dead once `dec_refpoints` & `dec_query_pos` are computed)
        let mut s4_cur = post_s4_pool;
        let ts_prenorm = alloc_at(&mut s4_cur, spatial_tokens * dec_d);
        let ts_mem_norm = alloc_at(&mut s4_cur, spatial_tokens * dec_d);
        let ts_cls_logits = alloc_at(&mut s4_cur, spatial_tokens * num_classes);
        let ts_selected_mem = alloc_at(&mut s4_cur, num_queries * dec_d);
        let ts_proposals = alloc_at(&mut s4_cur, num_queries * 4);
        let ts_enc_delta = alloc_at(&mut s4_cur, num_queries * 4);
        let dec_sine_embed = alloc_at(&mut s4_cur, num_queries * 2 * dec_d);

        // Stages 5 & 6 buffers (reuse `post_s4_pool`)
        let mut s56_cur = post_s4_pool;
        let dec_tgt = alloc_at(&mut s56_cur, num_queries * dec_d);
        let dec_qpos_in = alloc_at(&mut s56_cur, num_queries * dec_d);
        let dec_after_sa = alloc_at(&mut s56_cur, num_queries * dec_d);
        let dec_after_ca = alloc_at(&mut s56_cur, num_queries * dec_d);
        let s5_sub_base = s56_cur;
        let mut s5_attn_cur = s5_sub_base;
        let dec_sa_q = alloc_at(&mut s5_attn_cur, num_queries * dec_d);
        let dec_sa_k = alloc_at(&mut s5_attn_cur, num_queries * dec_d);
        let dec_sa_v = alloc_at(&mut s5_attn_cur, num_queries * dec_d);
        let dec_ca_val = alloc_at(&mut s5_attn_cur, spatial_tokens * dec_d);
        let dec_ca_offsets = alloc_at(&mut s5_attn_cur, num_queries * ca_off_dim);
        let dec_ca_logits = alloc_at(&mut s5_attn_cur, num_queries * ca_w_dim);
        let mut s5_ffn_cur = s5_sub_base;
        let dec_ffn = alloc_at(&mut s5_ffn_cur, num_queries * dec_ffn_d);
        let mut s6_cur = s5_attn_cur.max(s5_ffn_cur);
        let dec_hs_final = alloc_at(&mut s6_cur, num_queries * dec_d);
        let pred_logits = alloc_at(&mut s6_cur, num_queries * num_classes);
        let pred_box_delta = alloc_at(&mut s6_cur, num_queries * 4);

        let peak = s1_cur
            .max(s2_end)
            .max(s3_cur)
            .max(s4_cur)
            .max(s6_cur)
            .max(65536);

        Self {
            im2col,
            patch_proj,
            stem_out,
            enc_hidden,
            enc_mid,
            enc_norm,
            enc_qkv,
            enc_attn_out,
            enc_ffn,
            feat_concat,
            proj_tmp256,
            proj_silu256,
            c2f_cat,
            conv_tmp128_a,
            conv_tmp128_b,
            memory,
            ts_prenorm,
            ts_mem_norm,
            ts_cls_logits,
            ts_selected_mem,
            ts_proposals,
            ts_enc_delta,
            dec_refpoints,
            dec_sine_embed,
            dec_query_pos,
            dec_tgt,
            dec_qpos_in,
            dec_sa_q,
            dec_sa_k,
            dec_sa_v,
            dec_after_sa,
            dec_ca_val,
            dec_ca_offsets,
            dec_ca_logits,
            dec_after_ca,
            dec_ffn,
            dec_tmp_a,
            dec_tmp_b,
            dec_hs_final,
            pred_logits,
            pred_box_delta,
            total_bytes: peak,
        }
    }
}

#[derive(Clone, Debug)]
pub struct DetectedObject {
    pub rank: usize,
    pub class_id: u32,
    pub class_name: &'static str,
    pub query_id: u32,
    pub score: f32,
    pub cxcywh: [f32; 4],
    pub xyxy_px: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct QmdTraceMeta {
    pub index: usize,
    pub stage: &'static str,
    pub kernel: KernelId,
    pub grid: GridDim,
    pub block: BlockDim,
}

pub struct RfDetrCompiledEngine {
    pub weights: LoadedFlatWeights,
    arena_buf: MappedGpuBuffer,
    arena: ArenaOffsets,
    io_buf: MappedGpuBuffer,
    rgb_offset: usize,
    max_rgb_bytes: usize,
    _desc_buf: MappedGpuBuffer,
    qmd_base_va: u64,
    sync_base_va: u64,
    topk_page_va: u64,
    qmd_meta: Vec<QmdTraceMeta>,
    pb_buf: MappedGpuBuffer,
    pb_words: u32,
    pub qmd_count: usize,
    pub arena_bytes: usize,
    pub io_bytes: usize,
    pub desc_bytes: usize,
    src_w: u32,
    src_h: u32,
}

impl RfDetrCompiledEngine {
    /// Compile the full RF-DETR static inference graph into a single GPFIFO Pushbuffer.
    pub fn compile(
        ctx: &mut TegraGpuContext,
        weights: LoadedFlatWeights,
        src_w: u32,
        src_h: u32,
        postproc_min_score: f32,
    ) -> Result<Self, String> {
        let hdr = weights.header;
        let res = hdr.resolution as usize;
        let patch = hdr.patch_size as usize;
        let num_win = hdr.num_windows as usize;
        if patch == 0 || num_win == 0 || res % (patch * num_win) != 0 {
            return Err(format!(
                "invalid RF-DETR resolution={} patch={} num_windows={}",
                res, patch, num_win
            ));
        }

        let grid_h = res / patch;
        let grid_w = res / patch;
        let spatial_tokens = grid_h * grid_w;
        let win_h = grid_h / num_win;
        let win_w = grid_w / num_win;
        let toks_per_win = 1 + win_h * win_w;
        let num_win_sq = num_win * num_win;
        let win_tokens_total = num_win_sq * toks_per_win;

        let enc_d = hdr.d_model as usize;
        let enc_heads = hdr.num_heads as usize;
        let enc_head_dim = enc_d / enc_heads;
        let enc_ffn_d = enc_d * 4;
        let enc_layers = hdr.encoder_layers as usize;
        if enc_layers == 0 || enc_layers % 4 != 0 {
            return Err(format!("expected encoder_layers multiple of 4, got {enc_layers}"));
        }

        let dec_d = hdr.dec_d_model as usize;
        let dec_ffn_d = hdr.dec_ffn_dim as usize;
        let dec_layers = hdr.decoder_layers as usize;
        let num_queries = hdr.num_queries as usize;
        let num_classes = hdr.num_classes as usize;

        let ca_w_slice = weights.slice("dec.0.ca.attn_weights.weight")?;
        let ca_off_slice = weights.slice("dec.0.ca.sampling_offsets.weight")?;
        let ca_w_dim = ca_w_slice.dims[0] as usize; // e.g. 32 = 16 heads * 2 points
        let ca_off_dim = ca_off_slice.dims[0] as usize; // e.g. 64 = 16 heads * 2 points * 2
        if ca_off_dim != ca_w_dim * 2 {
            return Err(format!(
                "unexpected cross-attn offset/weight dims: offsets={ca_off_dim}, weights={ca_w_dim}"
            ));
        }
        // Standard RF-DETR P4 single-scale deformable attention uses 16 heads (head_dim = 16) when dec_d == 256
        let ca_heads: usize = if dec_d % 16 == 0 && ca_w_dim % 16 == 0 {
            16
        } else {
            8
        };
        let ca_points = ca_w_dim / ca_heads;
        let ca_head_dim = dec_d / ca_heads;
        let sa_heads: usize = 8;
        let sa_head_dim = dec_d / sa_heads;

        let patch_vec_dim = 3 * patch * patch;
        let arena = ArenaOffsets::plan(
            spatial_tokens,
            patch_vec_dim,
            win_tokens_total,
            enc_d,
            enc_ffn_d,
            dec_d,
            dec_ffn_d,
            num_queries,
            num_classes,
            ca_off_dim,
            ca_w_dim,
        );
        let arena_bytes = arena.total_bytes;

        // Allocate static GPU L2-cacheable intermediate feature-map arena
        let arena_buf = ctx
            .alloc_data_buffer(arena_bytes, CpuCachePolicy::WriteCombine, true)
            .map_err(|e| format!("failed allocating static feature arena: {e}"))?;
        let a_base = arena_buf.gpu_va;
        let ava = |off: usize| -> u64 { a_base + (off as u64) };

        // Allocate unified CPU<->GPU Input/Output buffer (right-sized to target image resolution)
        let rgb_offset = 4096usize; // 0..4096 holds 256B-aligned `TopKOutputPage`
        let needed_rgb = (src_w as usize) * (src_h as usize) * 3;
        let max_rgb_bytes = align256(needed_rgb.max(65536));
        let io_bytes = rgb_offset + max_rgb_bytes;
        let io_buf = ctx
            .alloc_data_buffer(io_bytes, CpuCachePolicy::WriteCombine, false)
            .map_err(|e| format!("failed allocating unified I/O buffer: {e}"))?;
        let topk_page_va = io_buf.gpu_va;
        let rgb_va = io_buf.gpu_va + (rgb_offset as u64);

        let mut qmds: Vec<PendingQmd> = Vec::with_capacity(220);

        let push_gemm = |qmds: &mut Vec<PendingQmd>,
                         a_va: u64,
                         b_slice: TensorGpuSlice,
                         bias_va: u64,
                         residual_va: u64,
                         c_va: u64,
                         m: u32,
                         n: u32,
                         k: u32,
                         act_mode: u32,
                         c_stride: u32| {
            let use_hfma2 = b_slice.packed_f16;
            qmds.push(PendingQmd {
                kernel: KernelId::DinoV2GemmF32,
                grid: GridDim::d2(n.div_ceil(64), m.div_ceil(64)),
                block: if use_hfma2 {
                    BlockDim::d2(8, 16)
                } else {
                    BlockDim::d2(16, 16)
                },
                params: pod_bytes(&DinoV2GemmParams {
                    a_va,
                    b_va: b_slice.gpu_va,
                    bias_va,
                    residual_va,
                    c_va,
                    m,
                    n,
                    k,
                    act_mode,
                    c_stride,
                    b_packed_f16: u32::from(use_hfma2),
                }),
            });
        };

        let push_ln = |qmds: &mut Vec<PendingQmd>,
                       input_va: u64,
                       gamma_va: u64,
                       beta_va: u64,
                       output_va: u64,
                       num_tokens: u32,
                       d_model: u32,
                       in_stride: u32,
                       out_stride: u32,
                       eps: f32,
                       act_mode: u32| {
            qmds.push(PendingQmd {
                kernel: KernelId::DinoV2LayerNorm,
                grid: GridDim::d1(num_tokens),
                block: BlockDim::d1(32),
                params: pod_bytes(&DinoV2LayerNormParams {
                    input_va,
                    gamma_va,
                    beta_va,
                    output_va,
                    num_tokens,
                    d_model,
                    in_stride,
                    out_stride,
                    eps,
                    act_mode,
                }),
            });
        };

        // ====================================================================
        // Stage 1: RGB Bilinear Resize + ImageNet Norm + Windowed Patch Stem
        // ====================================================================
        let total_dst_px = (res * res) as u32;
        qmds.push(PendingQmd {
            kernel: KernelId::RgbResizeNormIm2Col,
            grid: GridDim::d1(total_dst_px.div_ceil(256)),
            block: BlockDim::d1(256),
            params: pod_bytes(&RgbResizeIm2ColParams {
                rgb_va,
                im2col_out_va: ava(arena.im2col),
                src_w,
                src_h,
                dst_size: res as u32,
                patch_size: patch as u32,
                num_windows: num_win as u32,
                _pad: 0,
            }),
        });

        push_gemm(
            &mut qmds,
            ava(arena.im2col),
            weights.slice("stem.patch_proj.weight")?,
            weights.va("stem.patch_proj.bias")?,
            0,
            ava(arena.patch_proj),
            spatial_tokens as u32,
            enc_d as u32,
            patch_vec_dim as u32,
            0,
            enc_d as u32,
        );

        let stem_elems = (win_tokens_total * enc_d) as u32;
        qmds.push(PendingQmd {
            kernel: KernelId::DinoV2EmbedWinAssemble,
            grid: GridDim::d1(stem_elems.div_ceil(256)),
            block: BlockDim::d1(256),
            params: pod_bytes(&EmbedWinAssembleParams {
                patch_tokens_va: ava(arena.patch_proj),
                cls_token_va: weights.va("stem.cls_token")?,
                pos_embed_va: weights.va("stem.pos_embed")?,
                out_tokens_va: ava(arena.stem_out),
                grid_h: grid_h as u32,
                grid_w: grid_w as u32,
                num_windows: num_win as u32,
                d_model: enc_d as u32,
            }),
        });
        let stem_end = qmds.len();

        // ====================================================================
        // Stage 2: Windowed + Global DINOv2 Backbone & 4-Stage Feature Concat
        // ====================================================================
        // Matches `compute_window_block_indexes(out_feature_indexes)` in official `rfdetr`:
        // For 12 layers -> `out_feature_indexes = [3, 6, 9, 12]`, so 0-indexed blocks `{3, 6, 9}`
        // execute full global self-attention (`batch_count = 1, seq_len = 580`), while all other
        // blocks execute 2x2 windowed self-attention (`batch_count = 4, seq_len = 145`), and
        // multi-stage features are tapped after layers `2, 5, 8, 11` (`stage3, stage6, stage9, stage12`).
        let stage_stride = enc_layers / 4;
        let out_feature_indices: [usize; 4] = [
            stage_stride,
            stage_stride * 2,
            stage_stride * 3,
            stage_stride * 4,
        ];
        let enc_scale = 1.0f32 / ((enc_head_dim as f32).sqrt());
        let final_ln_w = weights.va("enc.final_ln.weight")?;
        let final_ln_b = weights.va("enc.final_ln.bias")?;

        for i in 0..enc_layers {
            let cur_in_va = if i == 0 {
                ava(arena.stem_out)
            } else {
                ava(arena.enc_hidden)
            };

            push_ln(
                &mut qmds,
                cur_in_va,
                weights.va(&format!("enc.{i}.norm1.weight"))?,
                weights.va(&format!("enc.{i}.norm1.bias"))?,
                ava(arena.enc_norm),
                win_tokens_total as u32,
                enc_d as u32,
                enc_d as u32,
                enc_d as u32,
                1e-6,
                0,
            );

            let enc_3d = (3 * enc_d) as u32;
            push_gemm(
                &mut qmds,
                ava(arena.enc_norm),
                weights.slice(&format!("enc.{i}.qkv.weight"))?,
                weights.va(&format!("enc.{i}.qkv.bias"))?,
                0,
                ava(arena.enc_qkv),
                win_tokens_total as u32,
                enc_3d,
                enc_d as u32,
                0,
                enc_3d,
            );

            let run_full_attn = out_feature_indices.contains(&i);
            let (attn_seq, attn_batches) = if run_full_attn || num_win <= 1 {
                (win_tokens_total as u32, 1u32)
            } else {
                (toks_per_win as u32, num_win_sq as u32)
            };
            let q_tiles = attn_seq.div_ceil(64);
            let fa_ctas = attn_batches * (enc_heads as u32) * q_tiles;
            let qkv_col_bytes = (enc_d * 4) as u64;
            qmds.push(PendingQmd {
                kernel: KernelId::DinoV2FlashAttn,
                grid: GridDim::d1(fa_ctas),
                block: BlockDim::d2(16, 16),
                params: pod_bytes(&DinoV2FlashAttnParams {
                    q_va: ava(arena.enc_qkv),
                    k_va: ava(arena.enc_qkv) + qkv_col_bytes,
                    v_va: ava(arena.enc_qkv) + 2 * qkv_col_bytes,
                    out_va: ava(arena.enc_attn_out),
                    seq_len: attn_seq,
                    num_heads: enc_heads as u32,
                    head_dim: enc_head_dim as u32,
                    scale: enc_scale,
                    batch_count: attn_batches,
                    qkv_stride: enc_3d,
                }),
            });

            push_gemm(
                &mut qmds,
                ava(arena.enc_attn_out),
                weights.slice(&format!("enc.{i}.out.weight"))?,
                weights.va(&format!("enc.{i}.out.bias"))?,
                cur_in_va,
                ava(arena.enc_mid),
                win_tokens_total as u32,
                enc_d as u32,
                enc_d as u32,
                0,
                enc_d as u32,
            );

            push_ln(
                &mut qmds,
                ava(arena.enc_mid),
                weights.va(&format!("enc.{i}.norm2.weight"))?,
                weights.va(&format!("enc.{i}.norm2.bias"))?,
                ava(arena.enc_norm),
                win_tokens_total as u32,
                enc_d as u32,
                enc_d as u32,
                enc_d as u32,
                1e-6,
                0,
            );

            push_gemm(
                &mut qmds,
                ava(arena.enc_norm),
                weights.slice(&format!("enc.{i}.fc1.weight"))?,
                weights.va(&format!("enc.{i}.fc1.bias"))?,
                0,
                ava(arena.enc_ffn),
                win_tokens_total as u32,
                enc_ffn_d as u32,
                enc_d as u32,
                1, // Exact GELU
                enc_ffn_d as u32,
            );

            push_gemm(
                &mut qmds,
                ava(arena.enc_ffn),
                weights.slice(&format!("enc.{i}.fc2.weight"))?,
                weights.va(&format!("enc.{i}.fc2.bias"))?,
                ava(arena.enc_mid),
                ava(arena.enc_hidden),
                win_tokens_total as u32,
                enc_d as u32,
                enc_ffn_d as u32,
                0,
                enc_d as u32,
            );

            // Check if 1-indexed stage `(i + 1)` is one of the 4 exported stages (`[3, 6, 9, 12]`)
            if let Some(stage_slot) = out_feature_indices.iter().position(|&st| st == i + 1) {
                qmds.push(PendingQmd {
                    kernel: KernelId::DinoV2StageUnwindowLnCat,
                    grid: GridDim::d1(spatial_tokens as u32),
                    block: BlockDim::d1(32),
                    params: pod_bytes(&StageUnwindowLnCatParams {
                        win_tokens_va: ava(arena.enc_hidden),
                        gamma_va: final_ln_w,
                        beta_va: final_ln_b,
                        dst_va: ava(arena.feat_concat),
                        grid_h: grid_h as u32,
                        grid_w: grid_w as u32,
                        num_windows: num_win as u32,
                        d_model: enc_d as u32,
                        dst_stride: (4 * enc_d) as u32,
                        dst_col_offset: (stage_slot * enc_d) as u32,
                        eps: 1e-6,
                        _pad: 0,
                    }),
                });
            }
        }
        let backbone_end = qmds.len();

        // ====================================================================
        // Stage 3: P4 `C2f` MultiScaleProjector + Output LayerNorm
        // ====================================================================
        let c2f_half = dec_d / 2;
        let c2f_cat_stride = (c2f_half * 5) as u32;

        // `proj.cv1`: 1x1 Conv(4*enc_d -> dec_d, bias=0) + LN(eps=1e-6) + SiLU -> c2f_cat[:, 0..256]
        push_gemm(
            &mut qmds,
            ava(arena.feat_concat),
            weights.slice("proj.cv1.weight")?,
            0,
            0,
            ava(arena.proj_tmp256),
            spatial_tokens as u32,
            dec_d as u32,
            (4 * enc_d) as u32,
            0,
            dec_d as u32,
        );
        push_ln(
            &mut qmds,
            ava(arena.proj_tmp256),
            weights.va("proj.cv1.ln.weight")?,
            weights.va("proj.cv1.ln.bias")?,
            ava(arena.c2f_cat),
            spatial_tokens as u32,
            dec_d as u32,
            dec_d as u32,
            c2f_cat_stride,
            1e-6,
            3, // SiLU
        );

        let conv_grid = GridDim::d2(
            (c2f_half as u32).div_ceil(64),
            (spatial_tokens as u32).div_ceil(64),
        );
        for b in 0..3usize {
            let in_col_bytes = (((1 + b) * c2f_half) * 4) as u64;
            let out_col_bytes = (((2 + b) * c2f_half) * 4) as u64;
            let w_cv1 = weights.slice(&format!("proj.m.{b}.cv1.weight"))?;
            let w_cv2 = weights.slice(&format!("proj.m.{b}.cv2.weight"))?;

            qmds.push(PendingQmd {
                kernel: KernelId::Conv3x3NhwcF32,
                grid: conv_grid,
                block: if w_cv1.packed_f16 {
                    BlockDim::d2(8, 16)
                } else {
                    BlockDim::d2(16, 16)
                },
                params: pod_bytes(&Conv3x3NhwcParams {
                    input_va: ava(arena.c2f_cat) + in_col_bytes,
                    weight_va: w_cv1.gpu_va,
                    output_va: ava(arena.conv_tmp128_a),
                    h: grid_h as u32,
                    w: grid_w as u32,
                    c_in: c2f_half as u32,
                    c_out: c2f_half as u32,
                    in_stride: c2f_cat_stride,
                    weight_packed_f16: u32::from(w_cv1.packed_f16),
                }),
            });
            push_ln(
                &mut qmds,
                ava(arena.conv_tmp128_a),
                weights.va(&format!("proj.m.{b}.cv1.ln.weight"))?,
                weights.va(&format!("proj.m.{b}.cv1.ln.bias"))?,
                ava(arena.conv_tmp128_b),
                spatial_tokens as u32,
                c2f_half as u32,
                c2f_half as u32,
                c2f_half as u32,
                1e-6,
                3, // SiLU
            );

            qmds.push(PendingQmd {
                kernel: KernelId::Conv3x3NhwcF32,
                grid: conv_grid,
                block: if w_cv2.packed_f16 {
                    BlockDim::d2(8, 16)
                } else {
                    BlockDim::d2(16, 16)
                },
                params: pod_bytes(&Conv3x3NhwcParams {
                    input_va: ava(arena.conv_tmp128_b),
                    weight_va: w_cv2.gpu_va,
                    output_va: ava(arena.conv_tmp128_a),
                    h: grid_h as u32,
                    w: grid_w as u32,
                    c_in: c2f_half as u32,
                    c_out: c2f_half as u32,
                    in_stride: c2f_half as u32,
                    weight_packed_f16: u32::from(w_cv2.packed_f16),
                }),
            });
            push_ln(
                &mut qmds,
                ava(arena.conv_tmp128_a),
                weights.va(&format!("proj.m.{b}.cv2.ln.weight"))?,
                weights.va(&format!("proj.m.{b}.cv2.ln.bias"))?,
                ava(arena.c2f_cat) + out_col_bytes,
                spatial_tokens as u32,
                c2f_half as u32,
                c2f_half as u32,
                c2f_cat_stride,
                1e-6,
                3, // SiLU
            );
        }

        // `proj.cv2`: 1x1 Conv(640 -> 256, bias=0) + LN(eps=1e-6) + SiLU -> `proj.out_ln`(eps=1e-6)
        push_gemm(
            &mut qmds,
            ava(arena.c2f_cat),
            weights.slice("proj.cv2.weight")?,
            0,
            0,
            ava(arena.proj_tmp256),
            spatial_tokens as u32,
            dec_d as u32,
            c2f_cat_stride,
            0,
            dec_d as u32,
        );
        push_ln(
            &mut qmds,
            ava(arena.proj_tmp256),
            weights.va("proj.cv2.ln.weight")?,
            weights.va("proj.cv2.ln.bias")?,
            ava(arena.proj_silu256),
            spatial_tokens as u32,
            dec_d as u32,
            dec_d as u32,
            dec_d as u32,
            1e-6,
            3, // SiLU
        );
        push_ln(
            &mut qmds,
            ava(arena.proj_silu256),
            weights.va("proj.out_ln.weight")?,
            weights.va("proj.out_ln.bias")?,
            ava(arena.memory),
            spatial_tokens as u32,
            dec_d as u32,
            dec_d as u32,
            dec_d as u32,
            1e-6,
            0,
        );
        let proj_end = qmds.len();

        // ====================================================================
        // Stage 4: Two-Stage Proposal Selection & 4D Reference Sine Encoding
        // ====================================================================
        push_gemm(
            &mut qmds,
            ava(arena.memory),
            weights.slice("ts.enc_output.weight")?,
            weights.va("ts.enc_output.bias")?,
            0,
            ava(arena.ts_prenorm),
            spatial_tokens as u32,
            dec_d as u32,
            dec_d as u32,
            0,
            dec_d as u32,
        );
        push_ln(
            &mut qmds,
            ava(arena.ts_prenorm),
            weights.va("ts.enc_output_norm.weight")?,
            weights.va("ts.enc_output_norm.bias")?,
            ava(arena.ts_mem_norm),
            spatial_tokens as u32,
            dec_d as u32,
            dec_d as u32,
            dec_d as u32,
            1e-5,
            0,
        );
        push_gemm(
            &mut qmds,
            ava(arena.ts_mem_norm),
            weights.slice("ts.class_embed.weight")?,
            weights.va("ts.class_embed.bias")?,
            0,
            ava(arena.ts_cls_logits),
            spatial_tokens as u32,
            num_classes as u32,
            dec_d as u32,
            0,
            num_classes as u32,
        );

        qmds.push(PendingQmd {
            kernel: KernelId::TwoStageTopKGather,
            grid: GridDim::d1(1),
            block: BlockDim::d1(256),
            params: pod_bytes(&TwoStageTopKGatherParams {
                mem_norm_va: ava(arena.ts_mem_norm),
                class_logits_va: ava(arena.ts_cls_logits),
                tgt_out_va: ava(arena.ts_selected_mem),
                prop_out_va: ava(arena.ts_proposals),
                grid_h: grid_h as u32,
                grid_w: grid_w as u32,
                d_model: dec_d as u32,
                num_classes: num_classes as u32,
                top_k: num_queries as u32,
                base_wh: 0.05,
            }),
        });

        // 3-layer ReLU MLP `ts.bbox.{0,1,2}`
        push_gemm(
            &mut qmds,
            ava(arena.ts_selected_mem),
            weights.slice("ts.bbox.0.weight")?,
            weights.va("ts.bbox.0.bias")?,
            0,
            ava(arena.dec_tmp_a),
            num_queries as u32,
            dec_d as u32,
            dec_d as u32,
            2, // ReLU
            dec_d as u32,
        );
        push_gemm(
            &mut qmds,
            ava(arena.dec_tmp_a),
            weights.slice("ts.bbox.1.weight")?,
            weights.va("ts.bbox.1.bias")?,
            0,
            ava(arena.dec_tmp_b),
            num_queries as u32,
            dec_d as u32,
            dec_d as u32,
            2, // ReLU
            dec_d as u32,
        );
        push_gemm(
            &mut qmds,
            ava(arena.dec_tmp_b),
            weights.slice("ts.bbox.2.weight")?,
            weights.va("ts.bbox.2.bias")?,
            0,
            ava(arena.ts_enc_delta),
            num_queries as u32,
            4,
            dec_d as u32,
            0,
            4,
        );

        let sine_dim = (dec_d / 2) as u32; // 128 -> 512 total
        qmds.push(PendingQmd {
            kernel: KernelId::TwoStageRefpointSine,
            grid: GridDim::d1(num_queries as u32),
            block: BlockDim::d1(sine_dim),
            params: pod_bytes(&TwoStageRefpointSineParams {
                prop_in_va: ava(arena.ts_proposals),
                enc_delta_va: ava(arena.ts_enc_delta),
                refpoint_embed_va: weights.va("dec.refpoint_embed")?,
                refpoints_out_va: ava(arena.dec_refpoints),
                sine_out_va: ava(arena.dec_sine_embed),
                num_queries: num_queries as u32,
                sine_dim,
            }),
        });

        // 2-layer ReLU MLP `dec.ref_point_head.{0,1}`: [300, 512] -> [300, 256]
        push_gemm(
            &mut qmds,
            ava(arena.dec_sine_embed),
            weights.slice("dec.ref_point_head.0.weight")?,
            weights.va("dec.ref_point_head.0.bias")?,
            0,
            ava(arena.dec_tmp_a),
            num_queries as u32,
            dec_d as u32,
            4 * sine_dim,
            2, // ReLU
            dec_d as u32,
        );
        push_gemm(
            &mut qmds,
            ava(arena.dec_tmp_a),
            weights.slice("dec.ref_point_head.1.weight")?,
            weights.va("dec.ref_point_head.1.bias")?,
            0,
            ava(arena.dec_query_pos),
            num_queries as u32,
            dec_d as u32,
            dec_d as u32,
            0,
            dec_d as u32,
        );
        let ts_end = qmds.len();

        // ====================================================================
        // Stage 5: Shallow Deformable Decoder Layers (`dec.0 .. dec.{L-1}`)
        // ====================================================================
        let query_elems = (num_queries * dec_d) as u32;
        let sa_scale = 1.0f32 / ((sa_head_dim as f32).sqrt());
        let sa_fa_ctas = (sa_heads as u32) * (num_queries as u32).div_ceil(64);
        let learned_query_feat_va = weights.va("dec.query_feat")?;

        for l in 0..dec_layers {
            let cur_tgt_va = if l == 0 {
                learned_query_feat_va
            } else {
                ava(arena.dec_tgt)
            };

            // Self-Attention: Q = K = tgt + query_pos, V = tgt
            qmds.push(PendingQmd {
                kernel: KernelId::ElementwiseAdd,
                grid: GridDim::d1(query_elems.div_ceil(256)),
                block: BlockDim::d1(256),
                params: pod_bytes(&ElementwiseAddParams {
                    a_va: cur_tgt_va,
                    b_va: ava(arena.dec_query_pos),
                    out_va: ava(arena.dec_qpos_in),
                    n: query_elems,
                    _pad: 0,
                }),
            });
            push_gemm(
                &mut qmds,
                ava(arena.dec_qpos_in),
                weights.slice(&format!("dec.{l}.sa.q.weight"))?,
                weights.va(&format!("dec.{l}.sa.q.bias"))?,
                0,
                ava(arena.dec_sa_q),
                num_queries as u32,
                dec_d as u32,
                dec_d as u32,
                0,
                dec_d as u32,
            );
            push_gemm(
                &mut qmds,
                ava(arena.dec_qpos_in),
                weights.slice(&format!("dec.{l}.sa.k.weight"))?,
                weights.va(&format!("dec.{l}.sa.k.bias"))?,
                0,
                ava(arena.dec_sa_k),
                num_queries as u32,
                dec_d as u32,
                dec_d as u32,
                0,
                dec_d as u32,
            );
            push_gemm(
                &mut qmds,
                cur_tgt_va,
                weights.slice(&format!("dec.{l}.sa.v.weight"))?,
                weights.va(&format!("dec.{l}.sa.v.bias"))?,
                0,
                ava(arena.dec_sa_v),
                num_queries as u32,
                dec_d as u32,
                dec_d as u32,
                0,
                dec_d as u32,
            );
            qmds.push(PendingQmd {
                kernel: KernelId::DinoV2FlashAttn,
                grid: GridDim::d1(sa_fa_ctas),
                block: BlockDim::d2(16, 16),
                params: pod_bytes(&DinoV2FlashAttnParams {
                    q_va: ava(arena.dec_sa_q),
                    k_va: ava(arena.dec_sa_k),
                    v_va: ava(arena.dec_sa_v),
                    out_va: ava(arena.dec_tmp_a),
                    seq_len: num_queries as u32,
                    num_heads: sa_heads as u32,
                    head_dim: sa_head_dim as u32,
                    scale: sa_scale,
                    batch_count: 1,
                    qkv_stride: 0,
                }),
            });
            push_gemm(
                &mut qmds,
                ava(arena.dec_tmp_a),
                weights.slice(&format!("dec.{l}.sa.out.weight"))?,
                weights.va(&format!("dec.{l}.sa.out.bias"))?,
                cur_tgt_va,
                ava(arena.dec_tmp_b),
                num_queries as u32,
                dec_d as u32,
                dec_d as u32,
                0,
                dec_d as u32,
            );
            push_ln(
                &mut qmds,
                ava(arena.dec_tmp_b),
                weights.va(&format!("dec.{l}.norm1.weight"))?,
                weights.va(&format!("dec.{l}.norm1.bias"))?,
                ava(arena.dec_after_sa),
                num_queries as u32,
                dec_d as u32,
                dec_d as u32,
                dec_d as u32,
                1e-5,
                0,
            );

            // Deformable Cross-Attention
            qmds.push(PendingQmd {
                kernel: KernelId::ElementwiseAdd,
                grid: GridDim::d1(query_elems.div_ceil(256)),
                block: BlockDim::d1(256),
                params: pod_bytes(&ElementwiseAddParams {
                    a_va: ava(arena.dec_after_sa),
                    b_va: ava(arena.dec_query_pos),
                    out_va: ava(arena.dec_qpos_in),
                    n: query_elems,
                    _pad: 0,
                }),
            });
            push_gemm(
                &mut qmds,
                ava(arena.memory),
                weights.slice(&format!("dec.{l}.ca.value_proj.weight"))?,
                weights.va(&format!("dec.{l}.ca.value_proj.bias"))?,
                0,
                ava(arena.dec_ca_val),
                spatial_tokens as u32,
                dec_d as u32,
                dec_d as u32,
                0,
                dec_d as u32,
            );
            push_gemm(
                &mut qmds,
                ava(arena.dec_qpos_in),
                weights.slice(&format!("dec.{l}.ca.sampling_offsets.weight"))?,
                weights.va(&format!("dec.{l}.ca.sampling_offsets.bias"))?,
                0,
                ava(arena.dec_ca_offsets),
                num_queries as u32,
                ca_off_dim as u32,
                dec_d as u32,
                0,
                ca_off_dim as u32,
            );
            push_gemm(
                &mut qmds,
                ava(arena.dec_qpos_in),
                weights.slice(&format!("dec.{l}.ca.attn_weights.weight"))?,
                weights.va(&format!("dec.{l}.ca.attn_weights.bias"))?,
                0,
                ava(arena.dec_ca_logits),
                num_queries as u32,
                ca_w_dim as u32,
                dec_d as u32,
                0,
                ca_w_dim as u32,
            );
            qmds.push(PendingQmd {
                kernel: KernelId::MsDeformCaFused,
                grid: GridDim::d1(query_elems.div_ceil(256)),
                block: BlockDim::d1(256),
                params: pod_bytes(&MsDeformCrossAttnParams {
                    value_va: ava(arena.dec_ca_val),
                    refpoints_va: ava(arena.dec_refpoints),
                    sampling_offsets_va: ava(arena.dec_ca_offsets),
                    attn_logits_va: ava(arena.dec_ca_logits),
                    out_va: ava(arena.dec_tmp_a),
                    num_queries: num_queries as u32,
                    num_heads: ca_heads as u32,
                    head_dim: ca_head_dim as u32,
                    num_points: ca_points as u32,
                    spatial_h: grid_h as u32,
                    spatial_w: grid_w as u32,
                }),
            });
            push_gemm(
                &mut qmds,
                ava(arena.dec_tmp_a),
                weights.slice(&format!("dec.{l}.ca.output_proj.weight"))?,
                weights.va(&format!("dec.{l}.ca.output_proj.bias"))?,
                ava(arena.dec_after_sa),
                ava(arena.dec_tmp_b),
                num_queries as u32,
                dec_d as u32,
                dec_d as u32,
                0,
                dec_d as u32,
            );
            push_ln(
                &mut qmds,
                ava(arena.dec_tmp_b),
                weights.va(&format!("dec.{l}.norm2.weight"))?,
                weights.va(&format!("dec.{l}.norm2.bias"))?,
                ava(arena.dec_after_ca),
                num_queries as u32,
                dec_d as u32,
                dec_d as u32,
                dec_d as u32,
                1e-5,
                0,
            );

            // FFN (ReLU) + Norm3
            push_gemm(
                &mut qmds,
                ava(arena.dec_after_ca),
                weights.slice(&format!("dec.{l}.ffn1.weight"))?,
                weights.va(&format!("dec.{l}.ffn1.bias"))?,
                0,
                ava(arena.dec_ffn),
                num_queries as u32,
                dec_ffn_d as u32,
                dec_d as u32,
                2, // ReLU
                dec_ffn_d as u32,
            );
            push_gemm(
                &mut qmds,
                ava(arena.dec_ffn),
                weights.slice(&format!("dec.{l}.ffn2.weight"))?,
                weights.va(&format!("dec.{l}.ffn2.bias"))?,
                ava(arena.dec_after_ca),
                ava(arena.dec_tmp_b),
                num_queries as u32,
                dec_d as u32,
                dec_ffn_d as u32,
                0,
                dec_d as u32,
            );
            push_ln(
                &mut qmds,
                ava(arena.dec_tmp_b),
                weights.va(&format!("dec.{l}.norm3.weight"))?,
                weights.va(&format!("dec.{l}.norm3.bias"))?,
                ava(arena.dec_tgt),
                num_queries as u32,
                dec_d as u32,
                dec_d as u32,
                dec_d as u32,
                1e-5,
                0,
            );
        }
        let dec_end = qmds.len();

        // ====================================================================
        // Stage 6: Final Decoder Norm, Class/BBox Heads & Top-K Unified Page
        // ====================================================================
        let final_in_va = if dec_layers == 0 {
            learned_query_feat_va
        } else {
            ava(arena.dec_tgt)
        };
        push_ln(
            &mut qmds,
            final_in_va,
            weights.va("dec.norm.weight")?,
            weights.va("dec.norm.bias")?,
            ava(arena.dec_hs_final),
            num_queries as u32,
            dec_d as u32,
            dec_d as u32,
            dec_d as u32,
            1e-5,
            0,
        );

        push_gemm(
            &mut qmds,
            ava(arena.dec_hs_final),
            weights.slice("head.class.weight")?,
            weights.va("head.class.bias")?,
            0,
            ava(arena.pred_logits),
            num_queries as u32,
            num_classes as u32,
            dec_d as u32,
            0,
            num_classes as u32,
        );

        push_gemm(
            &mut qmds,
            ava(arena.dec_hs_final),
            weights.slice("head.bbox.0.weight")?,
            weights.va("head.bbox.0.bias")?,
            0,
            ava(arena.dec_tmp_a),
            num_queries as u32,
            dec_d as u32,
            dec_d as u32,
            2, // ReLU
            dec_d as u32,
        );
        push_gemm(
            &mut qmds,
            ava(arena.dec_tmp_a),
            weights.slice("head.bbox.1.weight")?,
            weights.va("head.bbox.1.bias")?,
            0,
            ava(arena.dec_tmp_b),
            num_queries as u32,
            dec_d as u32,
            dec_d as u32,
            2, // ReLU
            dec_d as u32,
        );
        push_gemm(
            &mut qmds,
            ava(arena.dec_tmp_b),
            weights.slice("head.bbox.2.weight")?,
            weights.va("head.bbox.2.bias")?,
            0,
            ava(arena.pred_box_delta),
            num_queries as u32,
            4,
            dec_d as u32,
            0,
            4,
        );

        qmds.push(PendingQmd {
            kernel: KernelId::TopKDecodePostproc,
            grid: GridDim::d1(1),
            block: BlockDim::d1(32),
            params: pod_bytes(&TopKPostprocParams {
                class_logits_va: ava(arena.pred_logits),
                box_logits_va: ava(arena.pred_box_delta),
                refpoints_va: ava(arena.dec_refpoints),
                output_page_va: topk_page_va,
                num_queries: num_queries as u32,
                num_classes: num_classes as u32,
                top_k: MAX_TOPK_DETECTIONS as u32,
                frame_seq: 1,
                score_threshold: postproc_min_score,
                bbox_reparam: 1,
            }),
        });

        // ====================================================================
        // Materialize all QMDs + c[0x0] Constant Banks + Static Pushbuffer
        // ====================================================================
        let qmd_count = qmds.len();
        let qmd_section_off = 0usize;
        let cb0_section_off = align256(qmd_count * 256);
        let sync_section_off = align256(cb0_section_off + qmd_count * CBANK0_TOTAL_BYTES);
        let desc_total_bytes = align256(sync_section_off + qmd_count * 4).max(65536);

        let mut desc_buf = ctx
            .alloc_data_buffer(desc_total_bytes, CpuCachePolicy::WriteCombine, false)
            .map_err(|e| format!("failed allocating static QMD/c[0x0] arena: {e}"))?;

        let qmd_base_va = desc_buf.gpu_va + (qmd_section_off as u64);
        let cb0_base_va = desc_buf.gpu_va + (cb0_section_off as u64);
        let sync_base_va = desc_buf.gpu_va + (sync_section_off as u64);

        let mut pb = PushbufferBuilder::with_capacity(qmd_count * 12 + qmd_count + 32);
        // Self-resetting static Pushbuffer preamble: clear all inter-QMD sync words,
        // TopKOutputPage header, and channel report word via in-silicon I2M DMA (`sysmembar = true`).
        let zero_sync = vec![0u32; qmd_count];
        pb.emit_inline_write(sync_base_va, &zero_sync, false);
        pb.emit_inline_write(topk_page_va, &[0, 0, 0, 0], false);
        pb.emit_inline_write(ctx.report_semaphore_va(), &[0], true);
        pb.emit_invalidate_shader_caches(0x0000_1011);

        for (idx, item) in qmds.iter().enumerate() {
            let spec = kernel_spec(item.kernel);
            let (prog_off, prog_va, c2_opt) = ctx.kernel_placement(item.kernel);
            let cb0_off = cb0_section_off + idx * CBANK0_TOTAL_BYTES;
            let qmd_off = qmd_section_off + idx * 256;
            let sync_va = sync_base_va + ((idx * 4) as u64);
            let sync_payload = 0x2000_0000u32 | ((idx as u32) + 1);

            let cb0_img = build_cbank0_sm53(item.grid, item.block, &item.params);
            desc_buf.buf.write_bytes(cb0_off, &cb0_img);

            let qmd_words = encode_qmd_v01_07(&QmdLaunchDesc {
                program_offset: prog_off,
                program_gpu_va: prog_va,
                grid: item.grid,
                block: item.block,
                reg_count: spec.reg_count,
                shared_mem_bytes: spec.shared_mem_bytes,
                barrier_count: spec.barrier_count,
                cbank0_gpu_va: cb0_base_va + ((idx * CBANK0_TOTAL_BYTES) as u64),
                cbank0_size: CBANK0_TOTAL_BYTES as u32,
                cbank2_gpu_va: c2_opt,
                release0: Some(QmdReleaseSemaphore {
                    gpu_va: sync_va,
                    payload: sync_payload,
                }),
            });
            desc_buf.buf.write_pod(qmd_off, &qmd_words);

            pb.emit_launch_qmd(qmd_base_va + ((idx * 256) as u64));
            pb.emit_host_semaphore_acquire(sync_va, sync_payload);
        }

        // Final L2 dirty write-back flush + end-of-graph report semaphore
        pb.emit_invalidate_shader_caches(0x0000_1015);
        pb.emit_report_semaphore_release(ctx.report_semaphore_va(), REPORT_DONE_MAGIC);

        let pb_bytes_len = (pb.word_len() as usize) * 4;
        let mut pb_buf = ctx
            .alloc_ctrl_buffer(pb_bytes_len.max(4096))
            .map_err(|e| format!("failed allocating static pushbuffer: {e}"))?;
        pb_buf.buf.write_bytes(0, pb.as_bytes());

        let mut qmd_meta = Vec::with_capacity(qmd_count);
        for (idx, item) in qmds.iter().enumerate() {
            let stage = if idx < stem_end {
                "1.Stem"
            } else if idx < backbone_end {
                "2.DINOv2_Backbone"
            } else if idx < proj_end {
                "3.Projector_C2f"
            } else if idx < ts_end {
                "4.TwoStage_Init"
            } else if idx < dec_end {
                "5.Deform_Decoder"
            } else {
                "6.Head_TopK"
            };
            qmd_meta.push(QmdTraceMeta {
                index: idx,
                stage,
                kernel: item.kernel,
                grid: item.grid,
                block: item.block,
            });
        }

        Ok(Self {
            weights,
            arena_buf,
            arena,
            io_buf,
            rgb_offset,
            max_rgb_bytes,
            _desc_buf: desc_buf,
            qmd_base_va,
            sync_base_va,
            topk_page_va,
            qmd_meta,
            pb_buf,
            pb_words: pb.word_len(),
            qmd_count,
            arena_bytes,
            io_bytes,
            desc_bytes: desc_total_bytes,
            src_w,
            src_h,
        })
    }

    /// Execute 1 single-kickoff hardware PTIMER-instrumented pass and print per-stage,
    /// per-operator, and top-20 slowest QMD latencies in silicon.
    pub fn profile_in_silicon(&self, ctx: &mut TegraGpuContext, timeout_ms: u64) -> Result<(), String> {
        let ts_bytes = ((self.qmd_count + 2) * 16).max(4096);
        let ts_buf = ctx
            .alloc_ctrl_buffer(ts_bytes)
            .map_err(|e| format!("alloc profile ts_buf failed: {e}"))?;

        let mut prof_pb = PushbufferBuilder::with_capacity(self.qmd_count * 18 + 64);
        let zero_sync = vec![0u32; self.qmd_count];
        prof_pb.emit_inline_write(self.sync_base_va, &zero_sync, false);
        prof_pb.emit_inline_write(self.topk_page_va, &[0, 0, 0, 0], false);
        prof_pb.emit_inline_write(ctx.report_semaphore_va(), &[0], true);
        prof_pb.emit_invalidate_shader_caches(0x0000_1011);
        prof_pb.emit_report_timestamp_release(ts_buf.gpu_va, 0x7000_0000);

        for idx in 0..self.qmd_count {
            let sync_va = self.sync_base_va + ((idx * 4) as u64);
            let sync_payload = 0x2000_0000u32 | ((idx as u32) + 1);
            prof_pb.emit_launch_qmd(self.qmd_base_va + ((idx * 256) as u64));
            prof_pb.emit_host_semaphore_acquire(sync_va, sync_payload);
            prof_pb.emit_report_timestamp_release(
                ts_buf.gpu_va + (((idx + 1) * 16) as u64),
                0x7000_0000u32 | ((idx as u32) + 1),
            );
        }
        prof_pb.emit_invalidate_shader_caches(0x0000_1015);
        prof_pb.emit_report_semaphore_release(ctx.report_semaphore_va(), REPORT_DONE_MAGIC);

        let mut prof_pb_buf = ctx
            .alloc_ctrl_buffer(((prof_pb.word_len() as usize) * 4).max(4096))
            .map_err(|e| format!("alloc profile pushbuffer failed: {e}"))?;
        prof_pb_buf.buf.write_bytes(0, prof_pb.as_bytes());

        let wall_ns = ctx
            .submit_pushbuffer(&prof_pb_buf, prof_pb.word_len(), timeout_ms)
            .map_err(|e| e.to_string())?;
        ts_buf.buf.invalidate_cpu_cache();
        let raw = ts_buf.buf.as_slice();

        let read_ts = |slot: usize| -> u64 {
            let off = slot * 16;
            let lo = u32::from_le_bytes([raw[off + 8], raw[off + 9], raw[off + 10], raw[off + 11]]) as u64;
            let hi = u32::from_le_bytes([raw[off + 12], raw[off + 13], raw[off + 14], raw[off + 15]]) as u64;
            (hi << 32) | lo
        };

        let t0 = read_ts(0);
        let t_end = read_ts(self.qmd_count);
        let total_ticks = t_end.saturating_sub(t0);
        let ns_per_tick = if total_ticks > 0 {
            // Maxwell PTIMER is native 1.0 ns/tick; verify or scale if prescaled
            let ratio = (wall_ns as f64) / (total_ticks as f64);
            if (0.85..=1.15).contains(&ratio) {
                1.0
            } else {
                ratio
            }
        } else {
            1.0
        };

        let mut per_qmd_us = Vec::with_capacity(self.qmd_count);
        let mut stage_totals: BTreeMap<&'static str, (usize, f64)> = BTreeMap::new();
        let mut kernel_totals: BTreeMap<&'static str, (usize, f64)> = BTreeMap::new();

        for idx in 0..self.qmd_count {
            let dt_ticks = read_ts(idx + 1).saturating_sub(read_ts(idx));
            let us = (dt_ticks as f64) * ns_per_tick / 1000.0;
            let meta = &self.qmd_meta[idx];
            let kname = kernel_spec(meta.kernel).name;
            per_qmd_us.push((idx, us));

            let st = stage_totals.entry(meta.stage).or_insert((0, 0.0));
            st.0 += 1;
            st.1 += us;

            let kt = kernel_totals.entry(kname).or_insert((0, 0.0));
            kt.0 += 1;
            kt.1 += us;
        }

        let sum_us: f64 = per_qmd_us.iter().map(|&(_, u)| u).sum::<f64>().max(1.0);
        println!(
            "\n=== [uncuda] Hardware PTIMER Per-QMD Silicon Profile ({} QMDs) ===",
            self.qmd_count
        );
        println!(
            "  PTIMER Span    : {:.2} ms (ticks={}, ns/tick={:.4}) | Wall Kickoff: {:.2} ms",
            sum_us / 1000.0,
            total_ticks,
            ns_per_tick,
            (wall_ns as f64) / 1_000_000.0
        );

        println!("\n  --- [A] Stage Latency Breakdown ---");
        for (stage, (cnt, us)) in &stage_totals {
            println!(
                "    {:<20} | {:3} QMDs | {:8.3} ms | {:5.1}%",
                stage,
                cnt,
                us / 1000.0,
                (us / sum_us) * 100.0
            );
        }

        let mut k_sorted: Vec<(&'static str, usize, f64)> = kernel_totals
            .into_iter()
            .map(|(k, (c, u))| (k, c, u))
            .collect();
        k_sorted.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
        println!("\n  --- [B] Kernel Operator Hotspot Breakdown ---");
        for (kname, cnt, us) in &k_sorted {
            println!(
                "    {:<34} | {:3} calls | total={:8.3} ms | avg={:7.3} ms | {:5.1}%",
                kname,
                cnt,
                us / 1000.0,
                (us / (*cnt as f64)) / 1000.0,
                (us / sum_us) * 100.0
            );
        }

        let mut top_qmds = per_qmd_us.clone();
        top_qmds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        println!("\n  --- [C] Top-18 Individual QMD Bottlenecks ---");
        for &(idx, us) in top_qmds.iter().take(18) {
            let m = &self.qmd_meta[idx];
            println!(
                "    QMD #{:<3} {:<18} {:<32} grid=({},{},{}) blk=({},{},{}) | {:7.3} ms ({:4.1}%)",
                idx,
                m.stage,
                kernel_spec(m.kernel).name,
                m.grid.x,
                m.grid.y,
                m.grid.z,
                m.block.x,
                m.block.y,
                m.block.z,
                us / 1000.0,
                (us / sum_us) * 100.0
            );
        }
        Ok(())
    }

    pub fn pushbuffer_words(&self) -> u32 {
        self.pb_words
    }

    /// Stage an `RgbImage` directly into unified physical memory (`0` intermediate copies).
    pub fn upload_rgb_image(&mut self, img: &RgbImage) -> Result<(), String> {
        if img.width != self.src_w || img.height != self.src_h {
            return Err(format!(
                "image dimension mismatch: engine compiled for {}x{}, got {}x{}",
                self.src_w, self.src_h, img.width, img.height
            ));
        }
        if img.rgb.len() > self.max_rgb_bytes {
            return Err("input RGB exceeds pre-allocated unified I/O slab".into());
        }
        self.io_buf.buf.write_bytes(self.rgb_offset, &img.rgb);
        Ok(())
    }

    /// Execute the entire RF-DETR network in **1 single GPFIFO kickoff** and return GPU elapsed ns.
    pub fn step_once(&self, ctx: &TegraGpuContext, timeout_ms: u64) -> Result<u64, String> {
        let elapsed_ns = ctx
            .submit_pushbuffer(&self.pb_buf, self.pb_words, timeout_ms)
            .map_err(|e| e.to_string())?;
        let rep = ctx.read_report_semaphore();
        if rep != REPORT_DONE_MAGIC {
            return Err(format!(
                "static pushbuffer completion report mismatch: got 0x{rep:08x}, expected 0x{REPORT_DONE_MAGIC:08x}"
            ));
        }
        Ok(elapsed_ns)
    }

    /// Zero-copy read of the GPU-emitted `TopKOutputPage` from unified physical memory.
    pub fn read_detections(&self, score_threshold: f32) -> Result<Vec<DetectedObject>, String> {
        self.io_buf.buf.invalidate_range(0, core::mem::size_of::<TopKOutputPage>());
        let page = unsafe {
            core::ptr::read_volatile(self.io_buf.buf.cpu_ptr() as *const TopKOutputPage)
        };
        if page.magic != TOPK_OUTPUT_MAGIC {
            return Err(format!(
                "TopKOutputPage magic mismatch: got 0x{:08x}, expected 0x{:08x}",
                page.magic, TOPK_OUTPUT_MAGIC
            ));
        }
        let valid = (page.valid_count as usize).min(MAX_TOPK_DETECTIONS);
        let fw = self.src_w as f32;
        let fh = self.src_h as f32;
        let mut out = Vec::with_capacity(valid);
        for d in page.detections.iter().take(valid) {
            if d.score < score_threshold {
                continue;
            }
            let x1 = ((d.cx - 0.5 * d.w) * fw).clamp(0.0, fw);
            let y1 = ((d.cy - 0.5 * d.h) * fh).clamp(0.0, fh);
            let x2 = ((d.cx + 0.5 * d.w) * fw).clamp(0.0, fw);
            let y2 = ((d.cy + 0.5 * d.h) * fh).clamp(0.0, fh);
            out.push(DetectedObject {
                rank: out.len(),
                class_id: d.class_id,
                class_name: coco_class_name(d.class_id),
                query_id: d.query_id,
                score: d.score,
                cxcywh: [d.cx, d.cy, d.w, d.h],
                xyxy_px: [x1, y1, x2, y2],
            });
        }
        let _ = TopKDetection::default();
        Ok(out)
    }

    fn read_arena_f32_slice(&self, byte_offset: usize, count: usize) -> Vec<f32> {
        self.arena_buf.buf.invalidate_range(byte_offset, count * 4);
        let raw = &self.arena_buf.buf.as_slice()[byte_offset..byte_offset + count * 4];
        let mut vals = Vec::with_capacity(count);
        for c in raw.chunks_exact(4) {
            vals.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        vals
    }

    /// Extract the 6 intermediate & final stage tensor probes matching `tools/export_rfdw.py`.
    pub fn read_layer_probes(&self) -> BTreeMap<String, Vec<f32>> {
        let mut map = BTreeMap::new();
        map.insert(
            "stem_embeddings".into(),
            self.read_arena_f32_slice(self.arena.stem_out, 16),
        );
        map.insert(
            "backbone_concat_nhwc".into(),
            self.read_arena_f32_slice(self.arena.feat_concat, 16),
        );
        map.insert(
            "projector_memory_nhwc".into(),
            self.read_arena_f32_slice(self.arena.memory, 16),
        );
        map.insert(
            "decoder_hs_final".into(),
            self.read_arena_f32_slice(self.arena.dec_hs_final, 16),
        );
        map.insert(
            "pred_logits_q0".into(),
            self.read_arena_f32_slice(self.arena.pred_logits, 16),
        );

        let deltas = self.read_arena_f32_slice(self.arena.pred_box_delta, 16);
        let refs = self.read_arena_f32_slice(self.arena.dec_refpoints, 16);
        let mut boxes = Vec::with_capacity(16);
        for q in 0..4 {
            let b = q * 4;
            let (dx, dy, dw, dh) = (deltas[b], deltas[b + 1], deltas[b + 2], deltas[b + 3]);
            let (rcx, rcy, rw, rh) = (refs[b], refs[b + 1], refs[b + 2], refs[b + 3]);
            boxes.push(dx.mul_add(rw, rcx));
            boxes.push(dy.mul_add(rh, rcy));
            boxes.push(dw.exp() * rw);
            boxes.push(dh.exp() * rh);
        }
        map.insert("pred_boxes_q0_q3".into(), boxes);
        map
    }

    /// Audit stage-by-stage numerical accuracy and Top-K bounding-box IoU against PyTorch FP32 golden.
    pub fn compare_with_golden(
        &self,
        golden: &PyTorchGoldenBundle,
        compare_top_n: usize,
    ) -> Result<(Vec<ProbeDiffStat>, Vec<DetectionMatchStat>), String> {
        let gpu_probes = self.read_layer_probes();
        let mut probe_stats = Vec::new();
        for key in [
            "stem_embeddings",
            "backbone_concat_nhwc",
            "projector_memory_nhwc",
            "decoder_hs_final",
            "pred_logits_q0",
            "pred_boxes_q0_q3",
        ] {
            if let (Some(g_vec), Some(r_vec)) = (gpu_probes.get(key), golden.layer_probes.get(key)) {
                let n = g_vec.len().min(r_vec.len());
                let mut max_err = 0.0f32;
                let mut sum_err = 0.0f32;
                for i in 0..n {
                    let err = (g_vec[i] - r_vec[i]).abs();
                    if err > max_err {
                        max_err = err;
                    }
                    sum_err += err;
                }
                probe_stats.push(ProbeDiffStat {
                    name: key.to_string(),
                    count: n,
                    max_abs_err: max_err,
                    mean_abs_err: if n > 0 { sum_err / (n as f32) } else { 0.0 },
                });
            }
        }

        let all_gpu = self.read_detections(0.0)?;
        let n_cmp = compare_top_n.min(all_gpu.len()).min(golden.top25.len());
        let mut det_stats = Vec::with_capacity(n_cmp);
        for i in 0..n_cmp {
            let gd = &all_gpu[i];
            let rd = &golden.top25[i];
            let mut max_px_err = 0.0f32;
            for k in 0..4 {
                max_px_err = max_px_err.max((gd.xyxy_px[k] - rd.xyxy_px[k]).abs());
            }
            det_stats.push(DetectionMatchStat {
                rank: i,
                class_id: gd.class_id,
                class_name: gd.class_name.to_string(),
                query_id_gpu: gd.query_id,
                query_id_ref: rd.query_id,
                score_gpu: gd.score,
                score_ref: rd.score,
                score_abs_err: (gd.score - rd.score).abs(),
                box_max_px_err: max_px_err,
                iou: box_iou_xyxy(gd.xyxy_px, rd.xyxy_px),
            });
        }
        Ok((probe_stats, det_stats))
    }
}

#[cfg(test)]
mod tests {
    use super::{f32_to_f16_bits, pack_weight_f16_tiles};

    #[test]
    fn verify_ieee_f16_round_to_nearest_even_and_tile_pack() {
        assert_eq!(f32_to_f16_bits(0.0), 0x0000);
        assert_eq!(f32_to_f16_bits(-0.0), 0x8000);
        assert_eq!(f32_to_f16_bits(1.0), 0x3c00);
        assert_eq!(f32_to_f16_bits(-0.5), 0xb800);
        assert_eq!(f32_to_f16_bits(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_bits(100000.0), 0x7c00); // +Inf

        // Verify `[64, 16]` matrix packing layout `[bk in 0..16, bc in 0..64]`
        let mut mat = vec![0.0f32; 64 * 16];
        mat[3 * 16 + 5] = 1.0; // gn=3 (bc=3), gk=5 (bk=5) -> tile[5 * 64 + 3] = 0x3c00
        mat[63 * 16 + 15] = -0.5; // gn=63 (bc=63), gk=15 (bk=15) -> tile[15 * 64 + 63] = 0xb800
        let raw = unsafe {
            core::slice::from_raw_parts(mat.as_ptr() as *const u8, mat.len() * 4)
        };
        let mut packed = Vec::new();
        pack_weight_f16_tiles(raw, 64, 16, &mut packed);
        assert_eq!(packed.len(), 2048);
        let idx1 = (5 * 64 + 3) * 2;
        let idx2 = (15 * 64 + 63) * 2;
        assert_eq!(u16::from_le_bytes([packed[idx1], packed[idx1 + 1]]), 0x3c00);
        assert_eq!(u16::from_le_bytes([packed[idx2], packed[idx2 + 1]]), 0xb800);

        // Verify multi-tile `[130, 48]` packing (exercising `aarch64` NEON `vcvt_f16_f32` fast path
        // and partial-row zero-padding) matches scalar IEEE-754 `f32_to_f16_bits` bit-for-bit.
        let n = 130usize;
        let k = 48usize;
        let mut dense = vec![0.0f32; n * k];
        for r in 0..n {
            for c in 0..k {
                let idx = r * k + c;
                dense[idx] = match idx % 7 {
                    0 => ((idx as f32) * 0.001953125) - 6.25,
                    1 => -((idx as f32) * 0.00012207031),
                    2 => 6.1035156e-5 * ((c as f32) - 16.0), // subnormal/boundary range
                    3 => 0.0,
                    4 => -0.0,
                    5 => 1.0 + ((c as f32) * 0.00048828125), // RNE tie-breaking
                    _ => ((r as f32) - 65.0) * 0.125,
                };
            }
        }
        let dense_bytes = unsafe {
            core::slice::from_raw_parts(dense.as_ptr() as *const u8, dense.len() * 4)
        };
        let mut packed_dense = Vec::new();
        pack_weight_f16_tiles(dense_bytes, n, k, &mut packed_dense);
        let n_tiles = n.div_ceil(64);
        let k_tiles = k.div_ceil(16);
        assert_eq!(packed_dense.len(), n_tiles * k_tiles * 2048);
        for nt in 0..n_tiles {
            for kt in 0..k_tiles {
                let tile_base = (nt * k_tiles + kt) * 2048;
                for bk in 0..16 {
                    for bc in 0..64 {
                        let gn = nt * 64 + bc;
                        let gk = kt * 16 + bk;
                        let expected = if gn < n && gk < k {
                            f32_to_f16_bits(dense[gn * k + gk])
                        } else {
                            0u16
                        };
                        let off = tile_base + (bk * 64 + bc) * 2;
                        let got = u16::from_le_bytes([packed_dense[off], packed_dense[off + 1]]);
                        assert_eq!(
                            got, expected,
                            "mismatch at nt={nt}, kt={kt}, bk={bk}, bc={bc} (gn={gn}, gk={gk})"
                        );
                    }
                }
            }
        }
    }
}
