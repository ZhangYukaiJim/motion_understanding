# Penn Action VLM model and prompt sweep

Result snapshot: 2026-09-03.

## Setup

- Dataset: 30 Penn Action test clips, two per action class.
- Temporal input: 16 evenly sampled frames per clip.
- Conditions: original RGB, neutral-gray shaded MHR mesh over RGB, and shaded MHR mesh on black.
- Metric: closed-set top-1 accuracy over the 15 Penn Action labels.
- Models: `google/gemma-3-4b-it` in Transformers BF16, plus Ollama Q4_K_M builds of `gemma3:12b`
  (12.2B) and `qwen3.8:27b` (27.3B).
- Decoding: deterministic. Qwen CoT profiles use native thinking; Gemma CoT profiles use only an explicit internal
  reasoning instruction.
- Few-shot context: eight textual motion demonstrations. These are not image demonstrations.

Each complete prompt profile contains 90 predictions: 30 clips under each of the three input conditions.

## Results

| Model | Prompt | RGB | Mesh + background | Mesh only | Overall | Unparsed | Mean sec |
|---|---|---:|---:|---:|---:|---:|---:|
| Gemma 3 4B | baseline | 27/30 | 22/30 | 7/30 | 56/90 | 0 | n/a |
| Gemma 3 4B | condition v1 | 26/30 | 19/30 | 8/30 | 53/90 | 0 | 1.52 |
| Gemma 3 4B | condition v2 | 25/30 | 23/30 | 9/30 | 57/90 | 0 | 1.55 |
| Gemma 3 4B | CoT | 25/30 | 23/30 | 9/30 | 57/90 | 0 | 2.12 |
| Gemma 3 4B | few-shot | 23/30 | 17/30 | 6/30 | 46/90 | 0 | 1.57 |
| Gemma 3 4B | CoT + few-shot | 24/30 | 17/30 | 8/30 | 49/90 | 0 | 2.20 |
| Gemma 3 12B | baseline | 27/30 | 24/30 | 11/30 | 62/90 | 0 | 4.92 |
| Gemma 3 12B | condition v2 | 27/30 | 21/30 | 9/30 | 57/90 | 0 | 4.78 |
| Gemma 3 12B | CoT | 27/30 | 22/30 | 9/30 | 58/90 | 0 | 5.04 |
| Gemma 3 12B | few-shot | 28/30 | 22/30 | 10/30 | 60/90 | 0 | 5.01 |
| Qwen3.8 27B | baseline | 27/30 | 24/30 | 14/30 | 65/90 | 0 | 1.75 |
| Qwen3.8 27B | condition v2 | 26/30 | 22/30 | 17/30 | 65/90 | 0 | 1.82 |
| Qwen3.8 27B | CoT | 27/30 | 24/30 | 19/30 | 70/90 | 0 | 7.91 |
| Qwen3.8 27B | few-shot | 25/30 | 22/30 | 12/30 | 59/90 | 13 | 3.35 |
| Qwen3.8 27B | CoT + few-shot | **28/30** | **26/30** | **19/30** | **73/90** | 0 | 6.64 |

## Findings

1. Model scale helps most when visual evidence is weak. Moving from Gemma 3 4B to the Gemma 3 12B baseline adds
   six correct predictions, all from mesh inputs. Qwen3.8 27B adds another three over Gemma 3 12B, also entirely
   from mesh-only input.
2. Condition-specific wording alone is not reliably beneficial. It improves Gemma 3 4B by one overall and moves
   Qwen accuracy toward mesh-only without changing its overall score, but it reduces Gemma 3 12B by five.
3. Native Qwen reasoning is the strongest isolated intervention: CoT improves its mesh-only result from 14/30 to
   19/30 and overall accuracy from 65/90 to 70/90. The mean latency rises from 1.75 to 7.91 seconds.
4. Text-only few-shot examples produce demonstration bias when used alone. They hurt all three models. Qwen also
   emits 13 truncated or otherwise unparseable responses in this profile.
5. Qwen CoT plus few-shot is the best tested configuration at 73/90. It keeps the CoT mesh-only gain and adds three
   correct predictions across RGB and mesh-overlay inputs relative to CoT alone.

This is a small pilot rather than a statistically powered benchmark. The 4B Transformers run and the larger
Ollama runs also differ in quantization and serving stack, so model-size comparisons are directional rather than a
controlled scaling law. A stronger follow-up would use visual demonstrations selected from a disjoint training
split and repeat the comparison on NTU RGB videos once available.
