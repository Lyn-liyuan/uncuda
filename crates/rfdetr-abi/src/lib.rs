#![no_std]

//! Shared `#![no_std]` Host <-> GPU ABI contract for `uncuda` (*Un-CUDA your GPU*).
//!
//! Every kernel parameter struct is `#[repr(C, align(8))]` and uses explicit 64-bit
//! SMMU GPU virtual addresses (`u64`) rather than target-dependent pointers so that
//! `aarch64-unknown-linux-musl` host code and `nvptx64-nvidia-cuda` device code
//! share bit-identical constant bank (`c[0x0][0x140..]`) layouts.

/// Fixed SMMU 40-bit GPU Virtual Address regions used by `uncuda`.
pub mod smmu_map {
    /// Host FIFO / Pushbuffer / hardware completion semaphores (`4 KiB` pages).
    pub const CTRL_REGION_BASE_VA: u64 = 0x01_0000_0000;
    pub const CTRL_REGION_SIZE: u64 = 0x00_0400_0000; // 64 MiB

    /// External 4KB-granular DMA-BUF window (`4 KiB` small-page SMMU zone `< 0x0e_0000_0000`).
    pub const SMALL_DATA_REGION_BASE_VA: u64 = 0x02_0000_0000;
    pub const SMALL_DATA_REGION_SIZE: u64 = 0x00_2000_0000; // 512 MiB

    /// Bare SASS instruction region (`SET_PROGRAM_REGION_A/B`, `64 KiB` big pages).
    /// All stripped `.text.<kernel>` blobs reside here at 256-byte aligned offsets.
    pub const PROGRAM_REGION_BASE_VA: u64 = 0x0e_0000_0000;
    pub const PROGRAM_REGION_SIZE: u64 = 0x00_0100_0000; // 16 MiB

    /// Unified Data Arena (`64 KiB` big pages: `c[0x0]` constant banks, QMD descriptors,
    /// flat `.rfdw` weights, static feature map arena, and Top-K output page).
    pub const DATA_REGION_BASE_VA: u64 = 0x0f_0000_0000;
    pub const DATA_REGION_SIZE: u64 = 0x00_6000_0000; // 1.5 GiB

    /// Offset within NVIDIA Constant Bank `c[0x0]` where `ptx-kernel` parameters begin:
    /// - Maxwell/Pascal (`sm_53`..`sm_62`): `+0x140`
    /// - Volta/Turing/Ampere+ (`sm_70`..`sm_87`): `+0x160`
    pub const CBANK0_PARAM_OFFSET_SM53: usize = 0x140;
    pub const CBANK0_PARAM_OFFSET_SM70: usize = 0x160;
    pub const CBANK0_PARAM_OFFSET_SM87: usize = 0x160;
    pub const CBANK0_TOTAL_BYTES: usize = 0x200; // 512B per kernel launch slot
}

/// Magic header (`"RFD0"`) written by the GPU Top-K post-processor into unified memory.
pub const TOPK_OUTPUT_MAGIC: u32 = 0x3044_4652;
/// Magic header (`"RFDW"`) for zero-deserialization flat mmap weight files.
pub const FLAT_WEIGHTS_MAGIC: u32 = 0x5744_4652;
/// Current `.rfdw` flat weight format version (v2 includes self-describing tensor directory).
pub const FLAT_WEIGHTS_VERSION: u32 = 2;
/// Maximum fixed Top-K detections emitted per frame (NMS-free bipartite queries).
pub const MAX_TOPK_DETECTIONS: usize = 100;

/// Minimal closed-loop PoC & FMA latency verification kernel parameters (`32` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaxpyFmaParams {
    pub a_va: u64,
    pub b_va: u64,
    pub out_va: u64,
    pub alpha: f32,
    pub n: u32,
}

/// NV12 (`DMA-BUF`) bilinear resize + BT.601 YUV->RGB + ImageNet normalization
/// + ViT/DINOv2 patch linear projection + positional embedding fusion (`80` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Nv12PatchEmbedParams {
    pub y_plane_va: u64,
    pub uv_plane_va: u64,
    pub proj_weight_va: u64, // [d_model, 3 * patch_size * patch_size]
    pub proj_bias_va: u64,   // [d_model]
    pub pos_embed_va: u64,   // [num_patches, d_model]
    pub tokens_out_va: u64,  // [num_patches, d_model]
    pub src_w: u32,
    pub src_h: u32,
    pub y_stride: u32,
    pub uv_stride: u32,
    pub dst_grid_w: u32,
    pub dst_grid_h: u32,
    pub patch_size: u32,
    pub d_model: u32,
}

/// Static RGB (`u8 [src_h, src_w, 3]`) `align_corners=False` bilinear resize -> ImageNet
/// normalization -> windowed `P x P` patch-im2col matrix `[num_patches, 3 * P * P]` (`40` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RgbResizeIm2ColParams {
    pub rgb_va: u64,
    pub im2col_out_va: u64,
    pub src_w: u32,
    pub src_h: u32,
    pub dst_size: u32,
    pub patch_size: u32,
    pub num_windows: u32,
    pub _pad: u32,
}

/// Assemble windowed DINOv2 stem tokens `[num_windows^2, 1 + patches_per_win, d_model]`
/// from projected patch embeddings `[num_patches, d_model]`, `cls_token [d_model]`,
/// and spatial/class `position_embeddings [1 + num_patches, d_model]` (`48` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EmbedWinAssembleParams {
    pub patch_tokens_va: u64, // [num_windows^2 * patches_per_win, d_model]
    pub cls_token_va: u64,    // [d_model]
    pub pos_embed_va: u64,    // [1 + grid_h * grid_w, d_model] (0 = cls, 1.. = row-major grid)
    pub out_tokens_va: u64,   // [num_windows^2, 1 + patches_per_win, d_model]
    pub grid_h: u32,
    pub grid_w: u32,
    pub num_windows: u32,
    pub d_model: u32,
}

/// Extract spatial tokens (`1..`) from a windowed DINOv2 encoder stage
/// `[num_windows^2, 1 + patches_per_win, d_model]`, apply `encoder.layernorm` (`eps`),
/// undo `num_windows x num_windows` windowing back to `[grid_h * grid_w]`, and write directly
/// into channel slice `[dst_col_offset .. dst_col_offset + d_model]` of `feat_fuse` (`64` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StageUnwindowLnCatParams {
    pub win_tokens_va: u64,
    pub gamma_va: u64,
    pub beta_va: u64,
    pub dst_va: u64,
    pub grid_h: u32,
    pub grid_w: u32,
    pub num_windows: u32,
    pub d_model: u32,
    pub dst_stride: u32,
    pub dst_col_offset: u32,
    pub eps: f32,
    pub _pad: u32,
}

/// Inline-PTX Warp-Shuffle LayerNorm (+ optional activation & strided column slice) (`56` bytes).
/// Must launch with `blockDim.x = 32` (1 warp per token row).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DinoV2LayerNormParams {
    pub input_va: u64,  // [num_tokens, in_stride]
    pub gamma_va: u64,  // [d_model]
    pub beta_va: u64,   // [d_model]
    pub output_va: u64, // [num_tokens, out_stride] (pre-offset to target column slice)
    pub num_tokens: u32,
    pub d_model: u32,
    pub in_stride: u32,  // 0 => defaults to d_model
    pub out_stride: u32, // 0 => defaults to d_model
    pub eps: f32,
    /// `0` = identity, `1` = exact GELU, `2` = ReLU, `3` = SiLU.
    pub act_mode: u32,
}

/// Shared-Memory Tiled Dense Linear GEMM (`C = act(A * B^T + bias) + residual`) (`64` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DinoV2GemmParams {
    pub a_va: u64,        // [m, k] row-major
    pub b_va: u64,        // [n, k] row-major (transposed weights for coalesced loads)
    pub bias_va: u64,     // [n] (or 0 if disabled)
    pub residual_va: u64, // [m, n] row-major (or 0 if disabled)
    pub c_va: u64,        // [m, c_stride] row-major
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// `0` = identity, `1` = exact (erf) GELU, `2` = ReLU, `3` = SiLU.
    pub act_mode: u32,
    /// Row stride of `C` in elements (`0` => defaults to `n`).
    pub c_stride: u32,
    /// `0` => `b_va` is row-major FP32 `[n, k]`; `1` => pre-packed FP16 `[ceil(n/64), ceil(k/16), 16, 64]`.
    pub b_packed_f16: u32,
}

/// `3x3` (`stride=1, padding=1, bias=0`) NHWC 2D Convolution (`C2f` Bottleneck) (`48` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Conv3x3NhwcParams {
    pub input_va: u64,  // [h, w, in_stride] (pre-offset to input column slice if strided)
    pub weight_va: u64, // [c_out, c_in, 3, 3] FP32 or pre-packed FP16 [ceil(c_out/64), ceil(c_in*9/16), 16, 64]
    pub output_va: u64, // [h, w, c_out]
    pub h: u32,
    pub w: u32,
    pub c_in: u32,
    pub c_out: u32,
    pub in_stride: u32, // 0 => defaults to c_in
    pub weight_packed_f16: u32,
}

/// Batched Online-Softmax Shared-Memory Tiled FlashAttention (`56` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DinoV2FlashAttnParams {
    pub q_va: u64,   // [batch_count, seq_len, num_heads * head_dim]
    pub k_va: u64,   // [batch_count, seq_len, num_heads * head_dim]
    pub v_va: u64,   // [batch_count, seq_len, num_heads * head_dim]
    pub out_va: u64, // [batch_count, seq_len, num_heads * head_dim]
    pub seq_len: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub scale: f32,
    pub batch_count: u32, // 0 or 1 => single batch; 4 => 2x2 windowed attention
    /// Input row stride in `f32` elements for `q_va`, `k_va`, `v_va` (`0` => `num_heads * head_dim`).
    pub qkv_stride: u32,
}

/// Elementwise `f32` vector addition (`out[i] = a[i] + b[i]`) (`32` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElementwiseAddParams {
    pub a_va: u64,
    pub b_va: u64,
    pub out_va: u64,
    pub n: u32,
    pub _pad: u32,
}

/// Two-stage encoder proposal scoring, Top-K token selection, and anchor gather (`56` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoStageTopKGatherParams {
    pub mem_norm_va: u64,     // [grid_h * grid_w, d_model]
    pub class_logits_va: u64, // [grid_h * grid_w, num_classes]
    pub tgt_out_va: u64,      // [top_k, d_model]
    pub prop_out_va: u64,     // [top_k, 4] (cx, cy, w, h)
    pub grid_h: u32,
    pub grid_w: u32,
    pub d_model: u32,
    pub num_classes: u32,
    pub top_k: u32,
    pub base_wh: f32, // 0.05
}

/// Two-stage bounding-box reparameterization + 4D sinusoidal positional encoding (`48` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoStageRefpointSineParams {
    pub prop_in_va: u64,        // [num_queries, 4]
    pub enc_delta_va: u64,      // [num_queries, 4]
    pub refpoint_embed_va: u64, // [num_queries, 4] learned refpoint_embed.weight[:num_queries]
    pub refpoints_out_va: u64,  // [num_queries, 4] initialized decoder reference boxes
    pub sine_out_va: u64,       // [num_queries, 4 * sine_dim] in (pos_y, pos_x, pos_w, pos_h) order
    pub num_queries: u32,
    pub sine_dim: u32, // 128 -> 512 total
}

/// RF-DETR Shallow Decoder Multi-Scale Deformable Bilinear Sampling (`72` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MsDeformSamplingParams {
    /// Flattened multi-scale value pyramid `[total_spatial_tokens, num_heads * head_dim]`.
    pub value_va: u64,
    /// `[num_levels, 2]` pairs of `(level_h, level_w)` as `u32`.
    pub level_shapes_va: u64,
    /// `[num_levels]` starting spatial token index per pyramid level as `u32`.
    pub level_start_idx_va: u64,
    /// `[num_queries, num_heads, num_levels, num_points, 2]` normalized `(x, y)` in `[0, 1]`.
    pub sampling_locs_va: u64,
    /// `[num_queries, num_heads, num_levels, num_points]` normalized attention weights.
    pub attn_weights_va: u64,
    /// Output `[num_queries, num_heads * head_dim]`.
    pub out_va: u64,
    pub num_queries: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub num_levels: u32,
    pub num_points: u32,
    pub _pad: u32,
}

/// Fused Decoder Single/Multi-Scale Deformable Cross-Attention (`64` bytes):
/// Computes softmax over `num_levels * num_points` raw attention logits, converts
/// `4D` reference boxes + `sampling_offsets` into `[0, 1]` sampling locations, and
/// performs `align_corners=False, padding_mode="zeros"` bilinear sampling.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MsDeformCrossAttnParams {
    pub value_va: u64,            // [spatial_h * spatial_w, num_heads * head_dim]
    pub refpoints_va: u64,        // [num_queries, 4] (cx, cy, w, h)
    pub sampling_offsets_va: u64, // [num_queries, num_heads, num_points, 2]
    pub attn_logits_va: u64,      // [num_queries, num_heads, num_points] (pre-softmax)
    pub out_va: u64,              // [num_queries, num_heads * head_dim]
    pub num_queries: u32,
    pub num_heads: u32,
    pub head_dim: u32,
    pub num_points: u32,
    pub spatial_h: u32,
    pub spatial_w: u32,
}

/// NMS-Free Tail Top-K Decoder writing directly into CPU/GPU unified memory (`56` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TopKPostprocParams {
    /// Raw pre-sigmoid classification logits `[num_queries, num_classes]`.
    pub class_logits_va: u64,
    /// Raw box delta/logits `[num_queries, 4]`.
    pub box_logits_va: u64,
    /// Reference boxes `[num_queries, 4]` when `bbox_reparam == 1` (`0` if `bbox_reparam == 0`).
    pub refpoints_va: u64,
    /// GPU VA of `TopKOutputPage` in unified memory.
    pub output_page_va: u64,
    pub num_queries: u32,
    pub num_classes: u32,
    pub top_k: u32,
    pub frame_seq: u32,
    pub score_threshold: f32,
    /// `1` = `cx = dx*rw + rcx, w = exp(dw)*rw`, `0` = `sigmoid(box_logits)`.
    pub bbox_reparam: u32,
}

/// Bilinear 2D spatial feature upsampling (`align_corners=False`) in contiguous NHWC layout (`48` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BilinearUpsampleNhwcParams {
    pub src_va: u64, // [src_h, src_w, channels]
    pub dst_va: u64, // [dst_h, dst_w, channels]
    pub src_h: u32,
    pub src_w: u32,
    pub dst_h: u32,
    pub dst_w: u32,
    pub channels: u32,
    pub _pad: [u32; 3],
}

/// Depthwise `3x3` (`stride=1, padding=1, groups=channels`) NHWC 2D Convolution + Bias (`48` bytes).
/// Expects `weight_va` in `[3, 3, channels]` layout for 128-bit coalesced vector loads across channels.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DepthwiseConv3x3NhwcParams {
    pub input_va: u64,  // [h, w, channels]
    pub weight_va: u64, // [3, 3, channels]
    pub bias_va: u64,   // [channels] (or 0 if disabled)
    pub output_va: u64, // [h, w, channels]
    pub h: u32,
    pub w: u32,
    pub channels: u32,
    pub _pad: u32,
}

/// Segmentation mask contraction (`out[q, hw] = sum_c query[q, c] * spatial[hw, c] + *bias_va`) (`48` bytes).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegMaskLogitsParams {
    pub query_va: u64,   // [num_queries, interaction_dim]
    pub spatial_va: u64, // [spatial_tokens, interaction_dim]
    pub bias_va: u64,    // [1] scalar bias f32 (or 0 if disabled)
    pub out_va: u64,     // [num_queries, spatial_tokens]
    pub num_queries: u32,
    pub spatial_tokens: u32,
    pub interaction_dim: u32,
    pub _pad: u32,
}

/// Fixed-size 32-byte detection record written directly to unified memory by GPU.
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TopKDetection {
    pub score: f32,
    pub class_id: u32,
    pub query_id: u32,
    pub flags: u32,
    /// Normalized center-x, center-y, width, height in `[0.0, 1.0]`.
    pub cx: f32,
    pub cy: f32,
    pub w: f32,
    pub h: f32,
}

/// Cache-line & QMD-aligned unified memory output page (`3216` bytes, padded to `3328` / 256B).
#[repr(C, align(256))]
#[derive(Clone, Copy, Debug)]
pub struct TopKOutputPage {
    pub magic: u32,
    pub frame_seq: u32,
    pub valid_count: u32,
    /// Hardware QMD `RELEASE0` completion semaphore slot (`offset + 12`).
    pub hw_release_seq: u32,
    pub detections: [TopKDetection; MAX_TOPK_DETECTIONS],
}

impl TopKOutputPage {
    /// Byte offset of `hw_release_seq` from the start of `TopKOutputPage` (`12` bytes).
    pub const HW_RELEASE_SEQ_OFFSET: u64 = 12;

    pub const fn zeroed() -> Self {
        Self {
            magic: 0,
            frame_seq: 0,
            valid_count: 0,
            hw_release_seq: 0,
            detections: [TopKDetection {
                score: 0.0,
                class_id: 0,
                query_id: 0,
                flags: 0,
                cx: 0.0,
                cy: 0.0,
                w: 0.0,
                h: 0.0,
            }; MAX_TOPK_DETECTIONS],
        }
    }
}

/// Zero-deserialization flat weights file header (`.rfdw`, 64 bytes).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlatWeightsHeader {
    pub magic: u32,
    pub version: u32,
    pub d_model: u32,         // Encoder d_model (384 for DINOv2-Small)
    pub num_heads: u32,       // Encoder heads (6 for DINOv2-Small)
    pub patch_size: u32,      // 16
    pub encoder_layers: u32,  // 12
    pub decoder_layers: u32,  // 2 for RFDETRNano
    pub num_queries: u32,     // 300
    pub num_classes: u32,     // 91
    pub tensor_count: u32,
    pub payload_bytes: u64,
    pub resolution: u32,      // 384
    pub num_windows: u32,     // 2
    pub dec_d_model: u32,     // 256
    pub dec_ffn_dim: u32,     // 2048
}

/// 128-byte tensor directory entry inside `.rfdw` v2 (immediately following `FlatWeightsHeader`).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlatTensorEntry {
    /// NUL-padded ASCII tensor key (up to 80 bytes).
    pub name: [u8; 80],
    /// 256-byte aligned byte offset from the start of the `.rfdw` payload section.
    pub payload_offset: u64,
    /// Byte length of the raw `f32` tensor data.
    pub byte_len: u64,
    pub ndim: u32,
    /// `0` = `f32`, `1` = `f16`.
    pub dtype: u32,
    pub dims: [u32; 4],
    pub reserved: [u32; 2],
}

// Compile-time ABI size invariants (guarantees bit-exact host/device c[0x0] layout).
const _: () = {
    assert!(core::mem::size_of::<SaxpyFmaParams>() == 32);
    assert!(core::mem::size_of::<Nv12PatchEmbedParams>() == 80);
    assert!(core::mem::size_of::<RgbResizeIm2ColParams>() == 40);
    assert!(core::mem::size_of::<EmbedWinAssembleParams>() == 48);
    assert!(core::mem::size_of::<StageUnwindowLnCatParams>() == 64);
    assert!(core::mem::size_of::<DinoV2LayerNormParams>() == 56);
    assert!(core::mem::size_of::<DinoV2GemmParams>() == 64);
    assert!(core::mem::size_of::<Conv3x3NhwcParams>() == 48);
    assert!(core::mem::size_of::<DinoV2FlashAttnParams>() == 56);
    assert!(core::mem::size_of::<ElementwiseAddParams>() == 32);
    assert!(core::mem::size_of::<TwoStageTopKGatherParams>() == 56);
    assert!(core::mem::size_of::<TwoStageRefpointSineParams>() == 48);
    assert!(core::mem::size_of::<MsDeformSamplingParams>() == 72);
    assert!(core::mem::size_of::<MsDeformCrossAttnParams>() == 64);
    assert!(core::mem::size_of::<TopKPostprocParams>() == 56);
    assert!(core::mem::size_of::<BilinearUpsampleNhwcParams>() == 48);
    assert!(core::mem::size_of::<DepthwiseConv3x3NhwcParams>() == 48);
    assert!(core::mem::size_of::<SegMaskLogitsParams>() == 48);
    assert!(core::mem::size_of::<TopKDetection>() == 32);
    assert!(core::mem::size_of::<FlatWeightsHeader>() == 64);
    assert!(core::mem::size_of::<FlatTensorEntry>() == 128);
};
