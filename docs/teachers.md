# Teachers

Teachers live under `src/motion_understanding/models/vlm_teachers/` and must expose `encode_image(...) -> (B, N, D)`.

Current scaffolded backends:

- `siglip`
- `clip`
- frozen random fallback for offline smoke runs

To add a new teacher, implement a class matching the existing interface and register it in `registry.py`.
