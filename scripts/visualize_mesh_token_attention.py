"""Measure native Gemma 3 / Qwen3.5 vision block-zero attention on mesh frames."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shlex
import sys

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

from motion_understanding.utils.mesh_experiment import file_hash
from motion_understanding.visualization.vision_attention import (
    GemmaFirstLayer, QwenFirstLayer, rasterize_tokens, spatial_order,
    summarize_attention, verify_native_qkv,
)


def patch_coverage(images, height, width, patch):
    # Gray mesh fixtures have exactly black background. This is an explicit
    # silhouette heuristic, not suitable for arbitrary natural-image inputs.
    mask = np.stack([(np.asarray(image).max(-1) > 8).astype(np.float32) for image in images])
    border = np.concatenate((mask[:, 0], mask[:, -1], mask[:, :, 0], mask[:, :, -1]), axis=1)
    if border.mean() > .02 or mask.mean() > .5:
        raise ValueError("This silhouette heuristic requires gray meshes on black background")
    resized = F.interpolate(torch.from_numpy(mask)[:, None], size=(height, width), mode="area")
    return F.avg_pool2d(resized, patch, stride=patch)[:, 0].numpy()


def head_mean(maps):
    """Append an equal-head mean at index zero for report controls."""
    return np.concatenate((maps.mean(axis=1, keepdims=True), maps), axis=1)


def save_figure(output, images, maps, metadata):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize

    selected = [0, len(images) // 2, len(images) - 1]
    figure, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    norm = Normalize(0, 3)
    for row, name in enumerate(("gemma3", "qwen35")):
        for column, index in enumerate(selected):
            axis = axes[row, column]
            heat = maps[name][index, 1, 0]  # mesh queries, mean over heads
            height, width = metadata[name]["input_size"]
            backdrop = images[index].resize((width, height), Image.Resampling.BILINEAR)
            axis.imshow(backdrop)
            plotted = axis.imshow(heat * heat.size, cmap="magma", norm=norm,
                                  alpha=0.55, interpolation="nearest", extent=(-.5, width-.5, height-.5, -.5))
            axis.set_title(f'{metadata[name]["label"]} · frame {index:02d}')
            axis.set_axis_off()
    figure.colorbar(plotted, ax=axes.ravel().tolist(), shrink=.7,
                    label="Key attention / uniform attention (values ≥3 clipped)")
    figure.suptitle("First vision layer · silhouette-weighted queries · mean over 16 heads\n"
                   "Qwen maps repeat across each two-frame temporal patch")
    figure.savefig(output / "attention_comparison.png", dpi=150)
    plt.close(figure)


@torch.inference_mode()
def run(args):
    from transformers import Gemma3ImageProcessor, Qwen3VLVideoProcessor
    args.output.mkdir(parents=True, exist_ok=False)
    paths = sorted(args.frames_dir.glob("*.png"))
    if len(paths) < 2 or len(paths) % 2:
        raise ValueError("Provide an even, nonempty sequence of lossless mesh frames")
    images = [Image.open(path).convert("RGB") for path in paths]
    if len({image.size for image in images}) != 1:
        raise ValueError("Frames must share dimensions")
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[args.dtype]
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(0)
    models, maps, silhouettes, metadata = {}, {}, {}, {}

    gemma = GemmaFirstLayer(args.gemma_bundle, args.device, dtype)
    gemma_processor = Gemma3ImageProcessor.from_pretrained(args.gemma_bundle, local_files_only=True)
    gemma_inputs = gemma_processor(images=images, return_tensors="pt", do_pan_and_scan=False)["pixel_values"]
    _, _, gh, gw = gemma_inputs.shape
    patch = gemma.config.patch_size
    coverage = patch_coverage(images, gh, gw, patch)
    values, diagnostics = [], []
    for index, pixels in enumerate(gemma_inputs):
        pixels = pixels[None].to(args.device, dtype)
        qkv = gemma.qkv(pixels)
        native = verify_native_qkv(gemma, pixels, qkv) if index == 0 else None
        summary, diagnostic = summarize_attention(qkv[0][0], qkv[1][0],
            torch.from_numpy(coverage[index].reshape(-1)).to(args.device), chunk=args.query_chunk)
        values.append(head_mean(rasterize_tokens(summary.numpy(), gh//patch, gw//patch)))
        diagnostics.append(diagnostic)
        if native:
            models["gemma3"] = {"checkpoint": gemma.receipt, "verification": native}
        print(f"Gemma 3 frame {index + 1}/{len(images)}", flush=True)
    maps["gemma3"], silhouettes["gemma3"] = np.stack(values), coverage
    metadata["gemma3"] = {"label": "Gemma 3 4B", "grid": [gh//patch, gw//patch],
        "input_size": [gh, gw], "heads": gemma.config.num_attention_heads,
        "temporal_patch_size": 1, "diagnostics": diagnostics,
        "semantics": "Each frame has independent spatial attention; no cross-frame keys"}
    del gemma, qkv
    if args.device.startswith("cuda"):
        torch.cuda.empty_cache()

    qwen = QwenFirstLayer(args.qwen_bundle, args.device, dtype)
    qwen_processor = Qwen3VLVideoProcessor.from_pretrained(args.qwen_bundle, local_files_only=True)
    qwen_inputs = qwen_processor(videos=[np.stack([np.asarray(image) for image in images])],
        do_sample_frames=False, return_tensors="pt",
        size={"shortest_edge": 4096, "longest_edge": args.qwen_frame_pixels * len(images)})
    grid = qwen_inputs["video_grid_thw"].to(args.device)
    temporal, height, width = grid[0].tolist()
    patch, merge = qwen.config.patch_size, qwen.config.spatial_merge_size
    pixels = qwen_inputs["pixel_values_videos"].to(args.device, dtype)
    qkv = qwen.qkv(pixels, grid)
    models["qwen35"] = {"checkpoint": qwen.receipt,
                         "verification": verify_native_qkv(qwen, pixels, qkv, grid)}
    coverage = patch_coverage(images, height*patch, width*patch, patch)
    pair_coverage = coverage.reshape(temporal, qwen.config.temporal_patch_size, height, width).mean(1)
    values, diagnostics = [], []
    count = height * width
    for index in range(temporal):
        foreground = pair_coverage[index].reshape(-1)[spatial_order(height, width, merge)]
        summary, diagnostic = summarize_attention(qkv[0][:, index*count:(index+1)*count],
            qkv[1][:, index*count:(index+1)*count], torch.from_numpy(foreground).to(args.device),
            chunk=args.query_chunk)
        values.append(head_mean(rasterize_tokens(summary.numpy(), height, width, merge)))
        diagnostics.append(diagnostic)
        print(f"Qwen3.5 temporal patch {index + 1}/{temporal}", flush=True)
    repeat = qwen.config.temporal_patch_size
    maps["qwen35"] = np.repeat(np.stack(values), repeat, axis=0)
    silhouettes["qwen35"] = np.repeat(pair_coverage, repeat, axis=0)
    metadata["qwen35"] = {"label": "Qwen3.5 9B", "grid": [height, width],
        "input_size": [height*patch, width*patch], "heads": qwen.config.num_heads,
        "temporal_patch_size": repeat, "diagnostics": diagnostics,
        "video_grid_thw": grid.tolist(), "spatial_merge_size": merge,
        "semantics": "Each token contains two frames; spatial attention is isolated per temporal patch"}
    if any(parameter.requires_grad or parameter.grad is not None for parameter in qwen.parameters()):
        raise ValueError("Probe weights must remain frozen")
    np.savez_compressed(args.output / "attention_maps.npz", **maps,
                        **{name+"_silhouette": value for name, value in silhouettes.items()})
    receipt = {"scope": "Single gray mesh display clip, first vision layer; no action accuracy or pruning trial",
        "command": shlex.join([sys.executable, *sys.argv]), "torch": torch.__version__,
        "transformers": __import__("transformers").__version__, "dtype": args.dtype,
        "device": args.device, "tf32": False, "fps": args.fps, "frames": len(images),
        "query_modes": ["all queries (equal weight)", "mesh queries (silhouette coverage weight)"],
        "head_axis": "0 is the arithmetic head mean; 1..16 are native heads 0..15",
        "foreground": "max(RGB)>8 on lossless gray-mesh-on-black frames; area resize and patch mean",
        "frames_sha256": {str(path): file_hash(path) for path in paths},
        "maps_sha256": file_hash(args.output / "attention_maps.npz"),
        "models": models, "metadata": metadata,
        "code_sha256": {str(path): file_hash(path) for path in (
            Path(__file__), Path(__import__("motion_understanding.visualization.vision_attention",
                                           fromlist=["__file__"]).__file__))}}
    if (args.frames_dir / "source.json").exists():
        receipt["sample_source"] = json.loads((args.frames_dir / "source.json").read_text())
    (args.output / "attention_report.json").write_text(json.dumps(receipt, indent=2) + "\n")
    save_figure(args.output, images, maps, metadata)
    print(f"Saved first-layer report: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--gemma-bundle", type=Path, required=True)
    parser.add_argument("--qwen-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16")
    parser.add_argument("--fps", type=float, default=3)
    parser.add_argument("--query-chunk", type=int, default=128)
    parser.add_argument("--qwen-frame-pixels", type=int, default=200704)
    args = parser.parse_args()
    if not math.isfinite(args.fps) or args.fps <= 0 or args.query_chunk < 1:
        parser.error("fps and query-chunk must be positive")
    run(args)


if __name__ == "__main__":
    main()
