# Inference

`src/motion_understanding/inference/vlm_swap.py` provides a minimal runtime swap utility. It replaces a host model's `vision_model`, `vision_tower`, or `vision_encoder` with a wrapper that calls the student on `(scene_image, pose)` and returns a Hugging Face-style `BaseModelOutputWithPooling`.

This keeps the student aligned with common VLM vision-tower APIs while remaining lightweight for the scaffold stage.
