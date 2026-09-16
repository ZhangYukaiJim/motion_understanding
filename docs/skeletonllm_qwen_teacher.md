# SkeletonLLM with a local Qwen teacher

Selected on 2026-09-15 at the user's request. This is a **local-teacher variant**,
not a reproduction of the paper's GPT-4o teacher. The base NTU extension config,
existing results and training stages 1/2 are unchanged.

Activate without inference or interrupting training:

```bash
.venv/bin/python scripts/run_skeletonllm_teacher.py --stage configure \
  --teacher-config configs/eval/skeletonllm_teacher_qwen27b.yaml
```

This writes a separately locked `skeletonllm/teacher_config.json` and selection
record under the suite output root. The existing queue starts each stage in a
fresh runner process, so its future `teacher` stage discovers this selection
without restarting the current Stage-1 process or the queue. No API key is
required. Non-loopback teacher endpoints are rejected; the GPT paid-call gate
remains unchanged when no local selection exists.

## Input and supervision

- All 32,070 audited MQA training clips, restricted to seen classes and training
  subjects. No evaluation clips or unseen labels are used.
- Completed Stage-2 renderer weights, temporal GRU and NFM enabled; original
  upstream `render_file`, 12 chronological 448px frames, sampling seed 0.
- The teacher receives the true label and original upstream teacher instruction.
  This is label-conditioned explanation generation, not blind recognition.
- Native Ollama `/api/chat` takes an ordered image list instead of OpenAI's
  interleaved image blocks. System/instruction wording is unchanged; frame
  numbering, the actual prompt and image checksums are saved per sample.
- Model: existing local `qwen3.8:27b` tag, pinned digest in the config, Q4_K_M.
  This is the local deployment name, not a claim about an official model release.
- Temperature .2, seed 0, context 32768, 512 answer tokens. Invalid outputs retry
  up to three attempts; retries use 1024 tokens and incremented seeds. Each
  request's actual options are recorded. Native hidden thinking is disabled;
  the explicit answer still contains the requested motion explanation.
- Student inputs do not reveal the true label. The unmodified upstream
  `build_crdistill_annotation.py` constructs the final student annotation.

## Validation and resume

Generation requires exactly 12 checked frames and a completed Stage 2. Reject
truncated output, missing/incorrect/multiple terminal labels, label-only answers
and hidden-thinking markup. Failures are logged and retried, never relabeled or
filled with templated answers. Ten exhausted samples stop the run for inspection.

The first 100 accepted examples are selected round-robin across seen classes and
saved in `skeletonllm/teacher_qwen27b/preview.json`; generation then continues.
This preview is **format-checked, not manually reviewed for visual grounding**.
Giving the label to the teacher can still produce plausible but ungrounded
explanations, and these checks do not establish causal correctness.

Each successful response is flushed to `annotations/teacher_rationales.jsonl`.
On resume, duplicate/out-of-split records or changed contracts are rejected;
an incomplete final JSONL line is repaired. Frame export is also resumable.
Contracts include the model digest, settings, annotation/renderer/prompt/code
hashes. Stage 3 is blocked until all expected IDs are present and the completed
annotation checksum is recorded. Do not change code/settings midway through
generation; use a separate output root for a new teacher variant.

GPU work stays serial on physical GPU 1. Renderer export and teacher inference
run in separate processes; the local teacher is unloaded before student training.
The worker refuses to start GPU work while another compute process occupies GPU 1.
`--stage preflight` on `scripts/skeletonllm_local_teacher.py` checks model metadata
only and is safe while training runs. The configured Ollama server itself must
remain bound to GPU 1 (`CUDA_VISIBLE_DEVICES=1`).
