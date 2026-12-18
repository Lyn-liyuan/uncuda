#!/usr/bin/env python3
"""Export official Roboflow RF-DETR checkpoints into zero-deserialization `.rfdw` v2 flat weights.

Also generates optional PyTorch CPU FP32 Golden verification bundles (`.ppm` lossless RGB image
+ `pytorch_golden.json` raw logits/boxes/detections) to audit bit/numerical parity on Jetson silicon.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

FLAT_WEIGHTS_MAGIC = 0x5744_4652  # "RFDW"
FLAT_WEIGHTS_VERSION = 2


def align256(n: int) -> int:
    return (n + 255) & ~255


def load_rfdetr_variant(variant: str):
    import rfdetr

    cls_map = {
        "nano": rfdetr.RFDETRNano,
        "small": rfdetr.RFDETRSmall,
        "medium": rfdetr.RFDETRMedium,
        "base": rfdetr.RFDETRBase,
    }
    if variant not in cls_map:
        raise ValueError(f"Unsupported variant {variant!r}; choose from {sorted(cls_map)}")
    wrapper = cls_map[variant](device="cpu")
    net = wrapper.model.model
    assert net is not None
    net.cpu().eval()
    return wrapper, net


def collect_tensors(wrapper: Any, net: torch.nn.Module) -> tuple[dict[str, int], list[tuple[str, np.ndarray]]]:
    cfg = wrapper.model_config
    sd = net.state_dict()

    resolution = int(cfg.resolution) if isinstance(cfg.resolution, int) else int(cfg.resolution[0])
    patch_size = int(cfg.patch_size)
    num_windows = int(cfg.num_windows)
    enc_layers = int(cfg.out_feature_indexes[-1])
    dec_layers = int(cfg.dec_layers)
    num_queries = int(cfg.num_queries)

    cls_tok = sd["backbone.0.encoder.encoder.embeddings.cls_token"].detach().cpu().float().reshape(-1)
    d_model = int(cls_tok.shape[0])
    dino_cfg = net.backbone[0].encoder.encoder.config
    num_heads = int(dino_cfg.num_attention_heads)

    # Interpolate position_embeddings if checkpoint grid differs from target resolution
    pos_raw = sd["backbone.0.encoder.encoder.embeddings.position_embeddings"].detach().cpu().float()
    grid_sz = resolution // patch_size
    if pos_raw.shape[1] != 1 + grid_sz * grid_sz:
        cls_pos = pos_raw[:, :1, :]
        patch_pos = pos_raw[:, 1:, :]
        orig_g = int(round((patch_pos.shape[1]) ** 0.5))
        patch_pos = patch_pos.reshape(1, orig_g, orig_g, d_model).permute(0, 3, 1, 2)
        patch_pos = F.interpolate(
            patch_pos, size=(grid_sz, grid_sz), mode="bicubic", align_corners=False, antialias=True
        )
        patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, grid_sz * grid_sz, d_model)
        pos_raw = torch.cat([cls_pos, patch_pos], dim=1)
    pos_embed = pos_raw.squeeze(0)  # [1 + grid^2, d_model]

    tensors: list[tuple[str, np.ndarray]] = []

    def add(name: str, t: torch.Tensor) -> None:
        arr = np.ascontiguousarray(t.detach().cpu().to(torch.float32).numpy())
        if len(name.encode("ascii")) >= 80:
            raise ValueError(f"Tensor key too long (>=80B): {name}")
        if arr.ndim > 4:
            raise ValueError(f"Tensor {name} has ndim={arr.ndim} > 4")
        tensors.append((name, arr))

    # 1. Stem
    add("stem.cls_token", cls_tok)
    add("stem.pos_embed", pos_embed)
    add(
        "stem.patch_proj.weight",
        sd["backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.weight"].reshape(d_model, -1),
    )
    add(
        "stem.patch_proj.bias",
        sd["backbone.0.encoder.encoder.embeddings.patch_embeddings.projection.bias"],
    )

    # 2. DINOv2 Windowed Encoder Blocks (folding LayerScale lambda1 into output linear weights/biases)
    for i in range(enc_layers):
        p = f"backbone.0.encoder.encoder.encoder.layer.{i}"
        add(f"enc.{i}.norm1.weight", sd[f"{p}.norm1.weight"])
        add(f"enc.{i}.norm1.bias", sd[f"{p}.norm1.bias"])
        add(f"enc.{i}.q.weight", sd[f"{p}.attention.attention.query.weight"])
        add(f"enc.{i}.q.bias", sd[f"{p}.attention.attention.query.bias"])
        add(f"enc.{i}.k.weight", sd[f"{p}.attention.attention.key.weight"])
        add(f"enc.{i}.k.bias", sd[f"{p}.attention.attention.key.bias"])
        add(f"enc.{i}.v.weight", sd[f"{p}.attention.attention.value.weight"])
        add(f"enc.{i}.v.bias", sd[f"{p}.attention.attention.value.bias"])

        ls1 = sd[f"{p}.layer_scale1.lambda1"].float()
        out_w = sd[f"{p}.attention.output.dense.weight"].float() * ls1[:, None]
        out_b = sd[f"{p}.attention.output.dense.bias"].float() * ls1
        add(f"enc.{i}.out.weight", out_w)
        add(f"enc.{i}.out.bias", out_b)

        add(f"enc.{i}.norm2.weight", sd[f"{p}.norm2.weight"])
        add(f"enc.{i}.norm2.bias", sd[f"{p}.norm2.bias"])
        add(f"enc.{i}.fc1.weight", sd[f"{p}.mlp.fc1.weight"])
        add(f"enc.{i}.fc1.bias", sd[f"{p}.mlp.fc1.bias"])

        ls2 = sd[f"{p}.layer_scale2.lambda1"].float()
        fc2_w = sd[f"{p}.mlp.fc2.weight"].float() * ls2[:, None]
        fc2_b = sd[f"{p}.mlp.fc2.bias"].float() * ls2
        add(f"enc.{i}.fc2.weight", fc2_w)
        add(f"enc.{i}.fc2.bias", fc2_b)

    add("enc.final_ln.weight", sd["backbone.0.encoder.encoder.layernorm.weight"])
    add("enc.final_ln.bias", sd["backbone.0.encoder.encoder.layernorm.bias"])

    # 3. MultiScaleProjector (P4 C2f)
    p_proj = "backbone.0.projector.stages.0"
    cv1_w = sd[f"{p_proj}.0.cv1.conv.weight"]
    dec_d_model = int(cv1_w.shape[0])
    add("proj.cv1.weight", cv1_w.reshape(dec_d_model, -1))
    add("proj.cv1.ln.weight", sd[f"{p_proj}.0.cv1.bn.weight"])
    add("proj.cv1.ln.bias", sd[f"{p_proj}.0.cv1.bn.bias"])

    for b in range(3):
        add(f"proj.m.{b}.cv1.weight", sd[f"{p_proj}.0.m.{b}.cv1.conv.weight"])
        add(f"proj.m.{b}.cv1.ln.weight", sd[f"{p_proj}.0.m.{b}.cv1.bn.weight"])
        add(f"proj.m.{b}.cv1.ln.bias", sd[f"{p_proj}.0.m.{b}.cv1.bn.bias"])
        add(f"proj.m.{b}.cv2.weight", sd[f"{p_proj}.0.m.{b}.cv2.conv.weight"])
        add(f"proj.m.{b}.cv2.ln.weight", sd[f"{p_proj}.0.m.{b}.cv2.bn.weight"])
        add(f"proj.m.{b}.cv2.ln.bias", sd[f"{p_proj}.0.m.{b}.cv2.bn.bias"])

    add("proj.cv2.weight", sd[f"{p_proj}.0.cv2.conv.weight"].reshape(dec_d_model, -1))
    add("proj.cv2.ln.weight", sd[f"{p_proj}.0.cv2.bn.weight"])
    add("proj.cv2.ln.bias", sd[f"{p_proj}.0.cv2.bn.bias"])
    add("proj.out_ln.weight", sd[f"{p_proj}.1.weight"])
    add("proj.out_ln.bias", sd[f"{p_proj}.1.bias"])

    # 4. Two-Stage Encoder Proposal Head (Group 0 only for inference) & Query Embeddings
    add("ts.enc_output.weight", sd["transformer.enc_output.0.weight"])
    add("ts.enc_output.bias", sd["transformer.enc_output.0.bias"])
    add("ts.enc_output_norm.weight", sd["transformer.enc_output_norm.0.weight"])
    add("ts.enc_output_norm.bias", sd["transformer.enc_output_norm.0.bias"])
    add("ts.class_embed.weight", sd["transformer.enc_out_class_embed.0.weight"])
    add("ts.class_embed.bias", sd["transformer.enc_out_class_embed.0.bias"])
    for l_idx in range(3):
        add(f"ts.bbox.{l_idx}.weight", sd[f"transformer.enc_out_bbox_embed.0.layers.{l_idx}.weight"])
        add(f"ts.bbox.{l_idx}.bias", sd[f"transformer.enc_out_bbox_embed.0.layers.{l_idx}.bias"])

    add("dec.query_feat", sd["query_feat.weight"][:num_queries])
    add("dec.refpoint_embed", sd["refpoint_embed.weight"][:num_queries])
    add("dec.ref_point_head.0.weight", sd["transformer.decoder.ref_point_head.layers.0.weight"])
    add("dec.ref_point_head.0.bias", sd["transformer.decoder.ref_point_head.layers.0.bias"])
    add("dec.ref_point_head.1.weight", sd["transformer.decoder.ref_point_head.layers.1.weight"])
    add("dec.ref_point_head.1.bias", sd["transformer.decoder.ref_point_head.layers.1.bias"])

    # 5. Shallow Deformable Decoder Layers
    dec_ffn_dim = int(sd["transformer.decoder.layers.0.linear1.weight"].shape[0])
    for l_idx in range(dec_layers):
        dp = f"transformer.decoder.layers.{l_idx}"
        in_w = sd[f"{dp}.self_attn.in_proj_weight"]
        in_b = sd[f"{dp}.self_attn.in_proj_bias"]
        add(f"dec.{l_idx}.sa.q.weight", in_w[0:dec_d_model])
        add(f"dec.{l_idx}.sa.q.bias", in_b[0:dec_d_model])
        add(f"dec.{l_idx}.sa.k.weight", in_w[dec_d_model : 2 * dec_d_model])
        add(f"dec.{l_idx}.sa.k.bias", in_b[dec_d_model : 2 * dec_d_model])
        add(f"dec.{l_idx}.sa.v.weight", in_w[2 * dec_d_model : 3 * dec_d_model])
        add(f"dec.{l_idx}.sa.v.bias", in_b[2 * dec_d_model : 3 * dec_d_model])
        add(f"dec.{l_idx}.sa.out.weight", sd[f"{dp}.self_attn.out_proj.weight"])
        add(f"dec.{l_idx}.sa.out.bias", sd[f"{dp}.self_attn.out_proj.bias"])
        add(f"dec.{l_idx}.norm1.weight", sd[f"{dp}.norm1.weight"])
        add(f"dec.{l_idx}.norm1.bias", sd[f"{dp}.norm1.bias"])

        add(f"dec.{l_idx}.ca.value_proj.weight", sd[f"{dp}.cross_attn.value_proj.weight"])
        add(f"dec.{l_idx}.ca.value_proj.bias", sd[f"{dp}.cross_attn.value_proj.bias"])
        add(f"dec.{l_idx}.ca.sampling_offsets.weight", sd[f"{dp}.cross_attn.sampling_offsets.weight"])
        add(f"dec.{l_idx}.ca.sampling_offsets.bias", sd[f"{dp}.cross_attn.sampling_offsets.bias"])
        add(f"dec.{l_idx}.ca.attn_weights.weight", sd[f"{dp}.cross_attn.attention_weights.weight"])
        add(f"dec.{l_idx}.ca.attn_weights.bias", sd[f"{dp}.cross_attn.attention_weights.bias"])
        add(f"dec.{l_idx}.ca.output_proj.weight", sd[f"{dp}.cross_attn.output_proj.weight"])
        add(f"dec.{l_idx}.ca.output_proj.bias", sd[f"{dp}.cross_attn.output_proj.bias"])
        add(f"dec.{l_idx}.norm2.weight", sd[f"{dp}.norm2.weight"])
        add(f"dec.{l_idx}.norm2.bias", sd[f"{dp}.norm2.bias"])

        add(f"dec.{l_idx}.ffn1.weight", sd[f"{dp}.linear1.weight"])
        add(f"dec.{l_idx}.ffn1.bias", sd[f"{dp}.linear1.bias"])
        add(f"dec.{l_idx}.ffn2.weight", sd[f"{dp}.linear2.weight"])
        add(f"dec.{l_idx}.ffn2.bias", sd[f"{dp}.linear2.bias"])
        add(f"dec.{l_idx}.norm3.weight", sd[f"{dp}.norm3.weight"])
        add(f"dec.{l_idx}.norm3.bias", sd[f"{dp}.norm3.bias"])

    # 6. Final Norm & Detection Heads
    add("dec.norm.weight", sd["transformer.decoder.norm.weight"])
    add("dec.norm.bias", sd["transformer.decoder.norm.bias"])
    num_classes = int(sd["class_embed.weight"].shape[0])
    add("head.class.weight", sd["class_embed.weight"])
    add("head.class.bias", sd["class_embed.bias"])
    for l_idx in range(3):
        add(f"head.bbox.{l_idx}.weight", sd[f"bbox_embed.layers.{l_idx}.weight"])
        add(f"head.bbox.{l_idx}.bias", sd[f"bbox_embed.layers.{l_idx}.bias"])

    meta = {
        "d_model": d_model,
        "num_heads": num_heads,
        "patch_size": patch_size,
        "encoder_layers": enc_layers,
        "decoder_layers": dec_layers,
        "num_queries": num_queries,
        "num_classes": num_classes,
        "resolution": resolution,
        "num_windows": num_windows,
        "dec_d_model": dec_d_model,
        "dec_ffn_dim": dec_ffn_dim,
    }
    return meta, tensors


def write_rfdw(out_path: Path, meta: dict[str, int], tensors: list[tuple[str, np.ndarray]]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensor_count = len(tensors)

    # Compute 256-byte aligned payload offsets
    entries_bin = bytearray()
    payload_cursor = 0
    aligned_chunks: list[tuple[bytes, int]] = []

    for name, arr in tensors:
        raw = arr.tobytes(order="C")
        byte_len = len(raw)
        padded_len = align256(byte_len)
        pad_zeros = padded_len - byte_len

        name_bytes = name.encode("ascii")
        name_field = name_bytes + b"\x00" * (80 - len(name_bytes))
        dims = list(arr.shape) + [0] * (4 - arr.ndim)

        entry = struct.pack(
            "<80sQQII4I2I",
            name_field,
            payload_cursor,
            byte_len,
            arr.ndim,
            0,  # dtype 0 = f32
            dims[0],
            dims[1],
            dims[2],
            dims[3],
            0,
            0,
        )
        assert len(entry) == 128
        entries_bin.extend(entry)
        aligned_chunks.append((raw, pad_zeros))
        payload_cursor += padded_len

    # Pad header + directory up to a 256-byte boundary before payload begins
    dir_end = 64 + len(entries_bin)
    dir_pad = align256(dir_end) - dir_end

    header = struct.pack(
        "<10IQ4I",
        FLAT_WEIGHTS_MAGIC,
        FLAT_WEIGHTS_VERSION,
        meta["d_model"],
        meta["num_heads"],
        meta["patch_size"],
        meta["encoder_layers"],
        meta["decoder_layers"],
        meta["num_queries"],
        meta["num_classes"],
        tensor_count,
        payload_cursor,
        meta["resolution"],
        meta["num_windows"],
        meta["dec_d_model"],
        meta["dec_ffn_dim"],
    )
    assert len(header) == 64

    with open(out_path, "wb") as f:
        f.write(header)
        f.write(entries_bin)
        if dir_pad:
            f.write(b"\x00" * dir_pad)
        for raw, pad_zeros in aligned_chunks:
            f.write(raw)
            if pad_zeros:
                f.write(b"\x00" * pad_zeros)

    total_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[export_rfdw] Wrote {out_path} ({tensor_count} tensors, {total_mb:.2f} MiB)")


@torch.no_grad()
def export_golden_verification(wrapper: Any, net: torch.nn.Module, img_path: Path, out_dir: Path, resolution: int) -> None:
    from rfdetr.utilities.tensors import NestedTensor

    out_dir.mkdir(parents=True, exist_ok=True)
    pil_im = Image.open(img_path).convert("RGB")
    orig_w, orig_h = pil_im.size
    rgb_np = np.array(pil_im, dtype=np.uint8, copy=True)

    # Write lossless binary PPM (P6) so pure-Rust zero-dependency binary reads exact u8 RGB pixels
    ppm_path = out_dir / "input.ppm"
    with open(ppm_path, "wb") as f:
        f.write(f"P6\n{orig_w} {orig_h}\n255\n".encode("ascii"))
        f.write(rgb_np.tobytes(order="C"))

    # Exact PyTorch FP32 forward matching `rfdetr._prediction.core` (bilinear, align_corners=False, antialias=False)
    chw_u8 = torch.from_numpy(rgb_np).permute(2, 0, 1).unsqueeze(0).to(torch.float32) / 255.0
    resized = F.interpolate(chw_u8, size=(resolution, resolution), mode="bilinear", align_corners=False, antialias=False)
    mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
    normed = (resized - mean) / std
    mask = torch.zeros((1, resolution, resolution), dtype=torch.bool)

    # Capture intermediate layer probes for layer-by-layer parity verification on Jetson silicon
    layer_probes: dict[str, list[float]] = {}

    def make_hook(key: str, transform=None):
        def _hook(_mod, _inp, out):
            t = transform(out) if transform is not None else out
            flat = t.detach().cpu().float().contiguous().reshape(-1)
            layer_probes[key] = [float(x) for x in flat[:16].tolist()]
        return _hook

    hooks = [
        net.backbone[0].encoder.encoder.embeddings.register_forward_hook(make_hook("stem_embeddings")),
        net.backbone[0].encoder.register_forward_hook(
            make_hook(
                "backbone_concat_nhwc",
                lambda feats: torch.cat(feats, dim=1).permute(0, 2, 3, 1),
            )
        ),
        net.backbone[0].projector.register_forward_hook(
            make_hook(
                "projector_memory_nhwc",
                lambda outs: outs[0].permute(0, 2, 3, 1),
            )
        ),
        net.transformer.decoder.norm.register_forward_hook(make_hook("decoder_hs_final")),
    ]
    try:
        outputs = net(NestedTensor(normed, mask))
    finally:
        for h in hooks:
            h.remove()

    pred_logits = outputs["pred_logits"][0].cpu()  # [300, 91]
    pred_boxes = outputs["pred_boxes"][0].cpu()    # [300, 4] (cx, cy, w, h)
    layer_probes["pred_logits_q0"] = [float(x) for x in pred_logits[0, :16].tolist()]
    layer_probes["pred_boxes_q0_q3"] = [float(x) for x in pred_boxes[:4].reshape(-1).tolist()]

    probs = pred_logits.sigmoid().reshape(-1)
    num_classes = pred_logits.shape[1]
    sorted_idx = torch.argsort(probs, descending=True, stable=True)[:25]

    ctx = wrapper._prediction_context()
    id_to_name = ctx.class_id_to_name

    top_list = []
    for flat_idx in sorted_idx.tolist():
        score = float(probs[flat_idx].item())
        q_id = flat_idx // num_classes
        c_id = flat_idx % num_classes
        cx, cy, bw, bh = [float(x) for x in pred_boxes[q_id].tolist()]
        x1 = max(0.0, min(float(orig_w), (cx - 0.5 * bw) * orig_w))
        y1 = max(0.0, min(float(orig_h), (cy - 0.5 * bh) * orig_h))
        x2 = max(0.0, min(float(orig_w), (cx + 0.5 * bw) * orig_w))
        y2 = max(0.0, min(float(orig_h), (cy + 0.5 * bh) * orig_h))
        top_list.append(
            {
                "score": score,
                "class_id": c_id,
                "class_name": id_to_name.get(c_id, f"class_{c_id}"),
                "query_id": q_id,
                "cxcywh": [cx, cy, bw, bh],
                "xyxy_px": [x1, y1, x2, y2],
            }
        )

    golden = {
        "source_image": str(img_path),
        "orig_width": orig_w,
        "orig_height": orig_h,
        "resolution": resolution,
        "layer_probes": layer_probes,
        "top25": top_list,
    }
    golden_path = out_dir / "pytorch_golden.json"
    golden_path.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    print(f"[export_rfdw] Wrote {ppm_path} ({orig_w}x{orig_h}) & {golden_path}")
    for i, d in enumerate(top_list[:5]):
        print(
            f"  Golden #{i}: {d['class_name']} (id={d['class_id']}, q={d['query_id']}) "
            f"score={d['score']:.6f} cxcywh={[round(v, 5) for v in d['cxcywh']]} "
            f"xyxy={[round(v, 1) for v in d['xyxy_px']]}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RF-DETR weights to flat .rfdw v2 format")
    parser.add_argument("--variant", default="nano", choices=["nano", "small", "medium", "base"])
    parser.add_argument("--out", required=True, type=Path, help="Output .rfdw file path")
    parser.add_argument("--verify-image", type=Path, default=None, help="Optional RGB image for golden export")
    parser.add_argument("--verify-out", type=Path, default=None, help="Output directory for input.ppm + golden JSON")
    args = parser.parse_args()

    wrapper, net = load_rfdetr_variant(args.variant)
    meta, tensors = collect_tensors(wrapper, net)
    write_rfdw(args.out, meta, tensors)

    if args.verify_image is not None:
        verify_dir = args.verify_out or args.out.parent
        export_golden_verification(wrapper, net, args.verify_image, verify_dir, meta["resolution"])


if __name__ == "__main__":
    main()
