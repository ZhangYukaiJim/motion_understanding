"""Isolated original InternVL3 multi-image inference, JSONL requests on stdin."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import sys

import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--vision-batch-size", type=int, default=1)
    args = parser.parse_args()
    torch.manual_seed(0)
    with contextlib.redirect_stdout(sys.stderr):
        model = (
            AutoModel.from_pretrained(
                args.model_path,
                torch_dtype=torch.bfloat16,
                low_cpu_mem_usage=True,
                use_flash_attn=False,
                trust_remote_code=True,
                local_files_only=True,
            )
            .eval()
            .to("cuda:0")
        )
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            use_fast=False,
            local_files_only=True,
        )
    transform = T.Compose(
        [
            T.Resize((448, 448), interpolation=InterpolationMode.BICUBIC),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    # Independent frame encoding is identical in eval mode and bounds ViT memory.
    extract_feature = model.extract_feature
    model.extract_feature = lambda pixels: torch.cat(
        [extract_feature(part) for part in pixels.split(args.vision_batch_size)]
    )
    print(json.dumps({"ready": True}), flush=True)
    for line in sys.stdin:
        request = json.loads(line)
        if request.get("command") == "close":
            break
        try:
            frames = []
            for path in request["image_paths"]:
                with Image.open(path) as image:
                    frames.append(transform(image.convert("RGB")))
            pixels = torch.stack(frames).to(device="cuda:0", dtype=torch.bfloat16)
            question = (
                "".join(f"Frame{i + 1}: <image>\n" for i in range(len(frames)))
                + request["prompt"]
            )
            with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
                response = model.chat(
                    tokenizer,
                    pixels,
                    question,
                    {
                        "max_new_tokens": request.get("max_new_tokens", 192),
                        "do_sample": False,
                    },
                    num_patches_list=[1] * len(frames),
                    history=None,
                    return_history=False,
                )
            print(json.dumps({"response": response}), flush=True)
            del pixels, frames
        except Exception as exc:
            print(json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
