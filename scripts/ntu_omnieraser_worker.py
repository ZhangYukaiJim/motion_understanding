"""Run cached NTU static-background erasures in the existing OmniEraser environment."""

import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image


def main():
    plan = json.loads(Path(sys.argv[1]).read_text())
    cfg = plan["settings"]
    root = Path(cfg["omnieraser_root"])
    sys.path.insert(0, str(root / "scripts"))
    from run_base_example import build_pipeline, run_inference

    pipe = build_pipeline(
        str(root / "weights/base"),
        str(root / "weights/base-lora"),
        "cuda:0",
        True,
        False,
        True,
        True,
    )
    for job in plan["jobs"]:
        target = Path(job["root"])
        output = target / "static_background.png"
        if output.exists():
            continue
        image = Image.open(target / "inpaint_input.png").convert("RGB")
        mask = Image.open(target / "inpaint_mask.png").convert("RGB")
        size = image.size
        width, height = (max(16, round(d / 16) * 16) for d in size)
        result = run_inference(
            pipe,
            image.resize((width, height)),
            mask.resize((width, height), Image.Resampling.NEAREST),
            "There is nothing here.",
            cfg["omnieraser_steps"],
            3.5,
            cfg["omnieraser_seed"],
            width,
            height,
            "cuda:0",
        )
        result = np.asarray(result.resize(size))
        observed = np.asarray(
            Image.open(target / "observed_background.png").convert("RGB")
        ).copy()
        holes = np.asarray(mask)[..., 0] > 0
        observed[holes] = result[holes]
        Image.fromarray(observed).save(output)
        print(f"Erased {target.name}", flush=True)


if __name__ == "__main__":
    main()
