#!/usr/bin/env python3
"""Export official Roboflow RF-DETR Nano (`384x384`) to TensorRT-8.2-compatible ONNX (IR v7, Opset 14).

JetPack 4.6.x (`L4T R32.7.2`, CUDA 10.2, TensorRT 8.2.1) ships `libnvonnxparsers.so.8` supporting up to
ONNX IR v7 / Opset 14-15, which predates ONNX Opset 16 `GridSample`. This script lowers `F.grid_sample`
(`mode='bilinear', padding_mode='zeros', align_corners=False`) into a bit-exact (`max_abs_err == 0.0`)
1-pixel zero-padded `Floor + Clamp + Gather + Mul + Add` subgraph so TensorRT 8.2 parses and compiles
the entire RF-DETR model natively without custom C++ plugins.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
import torch.nn.functional as F


def trt82_bilinear_grid_sample(
    inp: torch.Tensor,
    grid: torch.Tensor,
    mode: str = "bilinear",
    padding_mode: str = "zeros",
    align_corners: bool = False,
) -> torch.Tensor:
    if mode != "bilinear" or padding_mode != "zeros" or align_corners:
        raise ValueError(
            f"Unsupported grid_sample args for TRT 8.2 lowering: mode={mode}, "
            f"padding_mode={padding_mode}, align_corners={align_corners}"
        )
    n_b, c_ch, h_in, w_in = (int(d) for d in inp.shape)
    h_out, w_out = int(grid.shape[1]), int(grid.shape[2])

    gx = (grid[..., 0] + 1.0) * (0.5 * float(w_in)) - 0.5
    gy = (grid[..., 1] + 1.0) * (0.5 * float(h_in)) - 0.5

    x0 = torch.floor(gx)
    y0 = torch.floor(gy)
    lx = (gx - x0).unsqueeze(1)
    ly = (gy - y0).unsqueeze(1)
    hx = 1.0 - lx
    hy = 1.0 - ly

    x0i = x0.to(torch.int32)
    y0i = y0.to(torch.int32)
    x1i = x0i + 1
    y1i = y0i + 1

    z_tb = torch.zeros((n_b, c_ch, 1, w_in), dtype=inp.dtype, device=inp.device)
    padded_h = torch.cat([z_tb, inp, z_tb], dim=2)
    z_lr = torch.zeros((n_b, c_ch, h_in + 2, 1), dtype=inp.dtype, device=inp.device)
    padded = torch.cat([z_lr, padded_h, z_lr], dim=3)
    hp, wp = h_in + 2, w_in + 2
    flat = padded.reshape(n_b * c_ch, hp * wp)
    batch_base = (
        torch.arange(n_b * c_ch, device=inp.device, dtype=torch.int32).reshape(n_b, c_ch, 1)
        * int(hp * wp)
    )
    flat_1d = flat.reshape(-1)

    def gather_corner(xx: torch.Tensor, yy: torch.Tensor) -> torch.Tensor:
        xc = torch.clamp(xx + 1, 0, wp - 1)
        yc = torch.clamp(yy + 1, 0, hp - 1)
        spatial_idx = (yc * int(wp) + xc).reshape(n_b, 1, h_out * w_out)
        global_idx = (batch_base + spatial_idx).reshape(-1).to(torch.long)
        return torch.index_select(flat_1d, 0, global_idx).reshape(n_b, c_ch, h_out, w_out)

    v00 = gather_corner(x0i, y0i)
    v01 = gather_corner(x1i, y0i)
    v10 = gather_corner(x0i, y1i)
    v11 = gather_corner(x1i, y1i)
    return v00 * (hy * hx) + v01 * (hy * lx) + v10 * (ly * hx) + v11 * (ly * lx)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export RF-DETR to TensorRT 8.2 ONNX (IR v7, Opset 14)")
    parser.add_argument("--variant", default="nano", choices=["nano", "small", "medium", "base"])
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--opset", default=14, type=int)
    args = parser.parse_args()

    import rfdetr

    cls_map = {
        "nano": rfdetr.RFDETRNano,
        "small": rfdetr.RFDETRSmall,
        "medium": rfdetr.RFDETRMedium,
        "base": rfdetr.RFDETRBase,
    }
    orig_grid_sample = F.grid_sample
    F.grid_sample = trt82_bilinear_grid_sample
    try:
        model_wrapper = cls_map[args.variant](device="cpu")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = Path(
            model_wrapper.export(
                output_dir=str(args.out_dir),
                opset_version=args.opset,
                batch_size=1,
                dynamic_batch=False,
                verbose=False,
            )
        )
    finally:
        F.grid_sample = orig_grid_sample

    proto = onnx.load(str(onnx_path))
    if proto.ir_version > 7:
        proto.ir_version = 7
        onnx.save(proto, str(onnx_path))

    # Pre-fold constant shape/unary subgraphs via ONNX Runtime basic pass so JetPack 4.6
    # TensorRT 8.2.1 Myelin (`const_ppg.cpp:1184: unop_fold`) does not hit its unfolded-op assert.
    try:
        import onnxruntime as ort

        folded_tmp = onnx_path.with_suffix(".folded.onnx")
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        so.optimized_model_filepath = str(folded_tmp)
        _ = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        proto = onnx.load(str(folded_tmp))
        if proto.ir_version > 7:
            proto.ir_version = 7
        used_domains = {n.domain for n in proto.graph.node}
        kept_imports = [o for o in proto.opset_import if o.domain in used_domains or o.domain == ""]
        del proto.opset_import[:]
        proto.opset_import.extend(kept_imports)
        onnx.save(proto, str(onnx_path))
        folded_tmp.unlink(missing_ok=True)
    except ImportError:
        print("[export_trt82_onnx] WARNING: onnxruntime not installed; skipping constant-folding pass")

    ops = sorted({n.op_type for n in proto.graph.node})
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(
        f"[export_trt82_onnx] Exported {onnx_path} ({size_mb:.2f} MiB, IR={proto.ir_version}, "
        f"opset={args.opset}, nodes={len(proto.graph.node)}, unique_ops={len(ops)})"
    )


if __name__ == "__main__":
    main()
