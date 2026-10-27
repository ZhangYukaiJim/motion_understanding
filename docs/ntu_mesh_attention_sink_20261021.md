# Background attention sinks and mesh-token dropping

October 21, 2026. The user requested an investigation of whether background
token removal deletes attention sinks and whether a small number of retained
background groups can recover action accuracy. Screening and full-test
confirmation are complete, and the final coverage/provenance audit passed.
Four calibrated original background groups per frame give a modest recovery:
**61.26% → 62.63% primary accuracy**, still below full **68.43%** and crop
**70.86%**. Native maps show later-layer background sinks, but their causal
contribution remains unresolved: the independent confirmation does not clearly
separate calibrated anchors from equal-budget random anchors.

## Hypothesis and controls

Background attention mass alone does not establish a sink: most original mesh
image groups are background. We measure concentration onto a few background
groups relative to uniform and equal-count random controls, separately in the
vision encoder and the LM's ordinary full-attention blocks. Qwen's DeltaNet
layers do not provide a softmax attention distribution and are not represented
by the LM attention plots. All attention diagnostics are inference-time probes,
not training, and no weights are updated.

Cropping also changes native resizing, mesh scale and positions, so full/drop/
crop differences alone cannot establish the sink explanation. A stage control
runs the complete original vision encoder and removes background features only
before the LM. This keeps native foreground representations while retaining
the same mesh-only LM token inventory and original positions as early dropping.
Recovery by this control would locate part of the damage in vision processing;
it would not by itself prove that a few sink tokens explain the damage.

## Recorded experiment contract

- Qwen3.5-9B, pinned revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`,
  HF BF16/SDPA, unchanged fallback DeltaNet implementation, TF32 disabled.
- Original 3,291 official-valid NTU60 48/12 held-out-action cross-subject clips,
  twelve chronological PNG inputs, native min/max pixel bounds 4,096/200,704.
- Unchanged Direct prompt, no thinking/examples, greedy EOS generation,
  maximum 192 new tokens, unchanged primary JSON parser and separate exact
  quoted allowed-label-field score. Invalid answers stay in the denominator.
- Each worker uses one GPU; the two workers cover disjoint partitions. CPU
  staging avoids the checkpoint loader's large temporary GPU allocation and
  checks complete loading. GPU occupancy is checked before loading.
- Model and original-frame hashes are checked. Full/drop controls in the
  screening stage are freshly generated and must exactly match saved responses.
  Historical full/drop/crop/background-pooling accuracy remains immutable and
  is reused in the final comparison, with hashes and complete coverage checks.
- Driver 580.178.04 matches the recent ToMe session and differs from the original
  full/drop/crop session's 580.173.02. Fresh control responses check inference
  agreement; this is not a fresh full-test baseline repeat.

## Screening and confirmation

Within each of the twelve actions, rank clip IDs by SHA256 of a fixed seed and
the sequence ID. The first ten per action form **120 screening clips**; the
first two per action also form **24 attention-diagnostic clips**. Selection
does not use predictions or correctness. The remaining **3,171 clips** are
reserved for confirmation. This is an exploratory subdivision of the official
test set, not a new training/validation split.

Screen these conditions on identical original images:

| Condition | Intervention |
| --- | --- |
| Full / drop | Fresh controls for the historical full and mesh-only paths |
| First1 / First4 | Keep first one/four original background groups per frame |
| Random4 | Keep four uniformly sampled background groups; fixed per-clip/frame seed |
| Sink4 / Sink16 | Keep four/sixteen background groups with highest block-zero incoming attention from mesh-covered groups |
| Sink4 + mass | Keep the same Sink4 anchors and add vision-only log(background count / retained background count) key bias |
| Late mesh | Run full native vision; retain only original foreground LM features |
| Late Sink4 | Run full native vision; retain foreground plus the same Sink4 LM features |

All anchors are complete original 2×2 native groups. No foreground groups are
removed, and no retained tokens are pooled, moved or synthesized. Text and
surviving vision/LM positions remain original. All-black frames retain zero
mesh tokens under the existing drop/late-mesh controls; anchor conditions
explicitly retain their configured background groups instead. No clips are
excluded. Sink4 + mass approximates background multiplicity with unchanged
representative features; it is not an exact conservation of attention or a
reproduction of prior pooled-background merging.

The initial native maps showed that stable later-layer hotspots differ from
block-zero peaks. Before confirmation or method selection, a separately
recorded screen extension used only the 24 unlabeled native diagnostic maps to
rank positions by mean background attention in blocks 17/26, prioritizing
positions that are background in at least 90% of diagnostic frames. The frozen
ranking was tested as **Deep1 / Deep4 / Deep4 + mass** on the same 120 screening
clips, alongside **Late Deep4** (the full native encoder followed by foreground
and calibrated-sink feature retention) and **Random1 / Random16**, complementing
the initial Random4 control. The extension is under `run_v3/deep_sink_extension` with its own
config, sources and receipts. Fixed positions require no online attention
selection in a production inference path; the diagnostic runner still computes
shared dense features and cannot establish their throughput.

The strongest early-drop intervention is selected by primary screening accuracy;
ties prefer fewer mean visual tokens and then the method name. Freeze this
selection before confirmation. The initial confirmation included the late-mesh
and Late Deep4 controls. After their poor screening results, the full trial was
narrowed to **Deep4 and matched Random4**. The original confirmation stopped
intentionally after 27 clips per worker; its partial records remain separate
under `run_v3/confirmation_v1` and do not contribute to the focused full-test
comparison. The focused trial started fresh under `run_v3/confirmation_focused_v1`
and completed all remaining 3,171 clips. Late controls keep their complete
120-clip diagnostic scope. The random control's fixed-seed screen predictions
are reused under the explicitly recorded `random4` → `random_match` alias with
the same budget, seed and selection implementation. Each condition's disjoint
screening and confirmation records form its full 3,291-clip score. Remaining-clip
confirmation is reported separately from the selection-influenced full-set score.

## Attention measurements and scope

Read-only vision hooks receive native normalized block inputs and native rotary
positions. FP32 softmax of rotated BF16 Q/K summarizes incoming attention from
all queries in mesh-containing groups (all queries for entirely black frames).
Head/query means are summed across each group's four key slots. Screening
selection uses block zero only; diagnostics also inspect vision blocks 8, 17
and 26. Per-layer top-four groups in the plot are descriptive oracles; later
layer rankings are not used to select the intervention's block-zero anchors.

LM hooks examine the last sixteen prompt queries in ordinary full-attention
blocks, using native Q/K normalization, rotary positions, GQA head expansion
and causal masking. They report foreground/background attention and the first
text token's received mass for full, early drop, Sink4 and late-mesh conditions.
These prompt-query diagnostics do not measure all generated-token queries.

The runner saves diagnostic elapsed time but shares dense encoder/selection
work across conditions. Those times exclude shared work and must not be
reported as throughput measurements. This trial concerns accuracy and a
mechanistic test; any subsequent speed benchmark must include selection costs.

## Artifacts and verification

Config: `configs/eval/ntu_mesh_attention_sink_20261021.json`.

Completed output root: `/data/shared/ntu_mesh_attention_sink_20261021/run_v3`.
The first startup (`run_v1`) stopped before inference because a normalization
guard compared a tuple with a list. The corrected guard checks numeric equality
before loading. The second startup (`run_v2`) passed native feature/logit/EOS
parity but stopped at a separate zero-bias custom-attention gate: passing a
zero SDPA bias selects a different BF16 dispatch than native `mask=None`.
The new isolated multiplicity-attention function uses `mask=None` for unit
mass; both v3 workers passed every exact native and unit-mass gate. Neither
failed startup contributed saved classification records. Keep these roots
separate.

`split.json` freezes the subset. Workers save contracts, immutable source
snapshots, loading/parity receipts, atomic per-condition predictions and status.
`selection.json` freezes the selected full-test conditions. Reports contain
CSV/JSON, PNG/SVG and an HTML overview. Source/frame hash checks and complete
unique coverage are required before reporting full-test scores.

The coordinator `scripts/queue_ntu_attention_sinks.py` used the recorded config
and `--focused-confirmation`: it froze the unlabeled calibration and screen
winner, then scheduled disjoint confirmation partitions on available GPUs.
Its final `queue_status.json` records `complete`; do not relaunch the completed
trial. Partitions can run sequentially on one free GPU without requiring a
second. The focused confirmation and final report are under
`run_v3/confirmation_focused_v1/`.

Final artifacts:

- [HTML report](/data/shared/ntu_mesh_attention_sink_20261021/run_v3/confirmation_focused_v1/report/report.html)
- [Comparison CSV](/data/shared/ntu_mesh_attention_sink_20261021/run_v3/confirmation_focused_v1/report/comparison.csv)
- [Summary JSON](/data/shared/ntu_mesh_attention_sink_20261021/run_v3/confirmation_focused_v1/report/summary.json)
- [Final validation receipt](/data/shared/ntu_mesh_attention_sink_20261021/run_v3/confirmation_focused_v1/report/validation.json)
- [Accuracy/token figure](/data/shared/ntu_mesh_attention_sink_20261021/run_v3/confirmation_focused_v1/report/comparison.png)
- [Native attention maps](/data/shared/ntu_mesh_attention_sink_20261021/run_v3/confirmation_focused_v1/report/attention_maps.png)
- [Attention diagnostics](/data/shared/ntu_mesh_attention_sink_20261021/run_v3/confirmation_focused_v1/report/attention_diagnostics.json)

The final audit verifies unique complete coverage, reparses raw responses,
checks original-frame hash receipts and frozen execution sources, and verifies
real native parity and all 240 fresh control responses. Torch is
`2.6.0+cu124`, Transformers is `5.8.1`; backend source hash
`641da34484f6b9769e28615c680cc4e3202afbf5bdbf1da7d56d5a3d678918c7`
matches the recent ToMe session. The worker source snapshots and checkpoint
loading receipts record the actual inference implementation.

## Completed screen and native diagnostics

All 120 screening clips completed for ten original and six additional
conditions. All **240 freshly decoded full/drop responses** match historical
references exactly. Deep4 tied First4 on primary accuracy and token count;
the frozen lexical tie-break selected Deep4. Screen primary / exact-label
accuracy is **62.50% / 65.00%**, versus drop **60.83% / 61.67%**, full
**65.00% / 65.83%**, and crop **66.67% / 67.50%**. Complete screen results are
in `run_v3/screen_report/comparison.csv`; do not compare these subset scores
directly with the full-test percentages.

The 24 native diagnostic clips show persistent background hotspots. In block
17, per-frame top-four background groups receive **35.41%** of mesh-query
attention, versus **1.70%** expected for four random background groups and
**2.22%** under uniform attention over all groups. Fixed Deep4 positions receive
**35.32%**; block-zero-selected Sink4 positions receive only **1.61%** there.
Calibration's first four original group indices are **9, 4, 125, 35** on the
native 10×18 group grid. Deep4 skips positions containing mesh and fills from
the frozen ranking, retaining four original unpooled background groups per
frame before vision block zero, with all foreground groups and original
vision/LM positions. At block 26, Deep4 positions receive **15.74%**, compared
with **1.45%** for block-zero-selected Sink4. These native attention patterns
identify sinks without establishing their causal contribution to accuracy;
the probes do not directly measure every altered vision distribution after pruning.

A native-processor CPU audit of those same 24 clips found cropping increased
mean mesh-containing groups **174.50 → 896.46 (5.14×)**. Total groups decreased
**2,160 → 1,277.92**. Thus crop/drop also changes foreground sampling resolution
substantially. The audit is not an accuracy or speed measurement and does not
establish which mechanism dominates.

All screen conditions use 120 clips; crop and background pooling reuse verified
historical outputs on those same IDs. These exploratory scores are not full-test
estimates:

| Condition | Primary JSON accuracy | Exact-label accuracy |
| --- | ---: | ---: |
| Full | 65.00% | 65.83% |
| Drop | 60.83% | 61.67% |
| Crop | 66.67% | 67.50% |
| Background pooling | 45.83% | 50.83% |
| First1 | 60.83% | 65.00% |
| First4 | 62.50% | 65.00% |
| Random4 | 59.17% | 60.83% |
| Block-zero Sink4 | 60.83% | 64.17% |
| Block-zero Sink16 | 61.67% | 65.83% |
| Sink4 + mass | 56.67% | 63.33% |
| Deep1 | 58.33% | 63.33% |
| Deep4 | 62.50% | 65.00% |
| Deep4 + mass | 50.83% | 65.00% |
| Random1 | 55.83% | 60.00% |
| Random16 | 60.83% | 64.17% |
| Late mesh | 52.50% | 57.50% |
| Late Sink4 | 44.17% | 58.33% |
| Late Deep4 | 47.50% | 59.17% |

Some mass-correction and late-drop responses retain the correct label but
produce malformed evidence JSON. Deep4 + mass has 17 correct exact-label
responses that the primary parser cannot score as correct. Neither mass
correction nor delayed pruning recovered accuracy in this screen; late-drop
conditions were not extended to the full test set.

## Completed full-test comparison

All conditions cover the same original **3,291 clips**, without exclusions.
Deep4 and Random4 combine disjoint fresh screening and confirmation outputs;
full/drop/crop/background pooling reuse audited historical predictions.

| Condition | Primary correct | Primary JSON accuracy | Exact-label accuracy | Mean LM visual tokens |
| --- | ---: | ---: | ---: | ---: |
| Full | 2,252 | 68.43% | 69.04% | 2,160.00 |
| Drop | 2,016 | 61.26% | 63.32% | 186.67 |
| Crop | 2,332 | 70.86% | 71.47% | 1,374.25 |
| Background pooling | 1,695 | 51.50% | 53.45% | 198.67 |
| **Deep4** | **2,061** | **62.63%** | **65.69%** | **234.67** |
| Matched Random4 | 2,020 | 61.38% | 63.99% | 234.67 |

Deep4 gains **1.37 pp primary** and **2.37 pp exact-label** over drop, with
250 improvements and 205 regressions under the primary metric. It recovers
**19.1%** of the full-versus-drop primary gap, while keeping **89.14% fewer
visual tokens than full**. It remains **5.80 pp below full** and **8.23 pp below
crop**. Random4 adds the same 48 visual tokens per twelve-image clip, controlling
for token budget.

Output adherence remains material. Primary invalid-label counts are 24 for
full, 98 for drop, 156 for Deep4 and 135 for Random4. Correct exact-label
responses rejected by the primary parser number 68 for drop, 101 for Deep4
and 86 for Random4. The exact-label metric accepts only unambiguous quoted
allowed labels; neither metric repairs JSON, normalizes synonyms or retries
generation.

## Independent confirmation and interpretation

The remaining **3,171 clips** were not used for selecting the method. Prioritize
this comparison when interpreting uncertainty; the full-set score includes
the 120 selection clips.

| Condition | Primary JSON accuracy | Exact-label accuracy |
| --- | ---: | ---: |
| Full reference | 68.56% | 69.16% |
| Drop reference | 61.27% | 63.39% |
| Crop reference | 71.02% | 71.62% |
| Deep4 | 62.63% | 65.72% |
| Matched Random4 | 61.46% | 64.11% |

Deep4 versus drop has **241 improvements / 198 regressions**, a **+1.356 pp**
primary change, descriptive paired-clip bootstrap 95% interval
**[+0.063, +2.649] pp**, and exact two-sided McNemar p≈0.0449. Against Random4,
it has **222 improvements / 185 regressions**, **+1.167 pp**, interval
**[−0.063, +2.428] pp**, and p≈0.0742. These clip statistics do not model
subject/camera dependence. The gain over plain dropping is modest, and
superiority to equal-budget random anchors remains uncertain on confirmation.

Effects differ across actions. Full-test Deep4-minus-drop primary changes
include walking towards each other **+18.68 pp**, put on shoe **+10.26 pp**,
sneezing/cough **−8.33 pp**, falling down **−5.45 pp**, and pushing someone
**−3.62 pp**. Retaining these anchors does not uniformly preserve motion cues.

The evidence supports stable later-layer background attention sinks and a
small accuracy recovery from keeping a few original background groups. It
does not establish that removal of those sinks alone explains the drop/crop
gap. Crop also substantially changes foreground sampling resolution, and even
full-native-vision late pruning failed to recover accuracy on the screen.
The fixed Deep4 ranking needs no per-input dense attention selection, but this
trial did not measure its FLOPs, throughput or peak memory; diagnostic elapsed
times share work and cannot support performance claims.

Focused verification recorded **42 passing CPU tests**, Ruff and
`git diff --check`. The tests cover attention normalization/chunking, frame
isolation, stable ranking, deterministic random controls, foreground retention,
original group order, blank frames and background multiplicity. Real-model
native/all-keep features, logits, EOS IDs, saved baseline response and unit-mass
custom-attention agreement passed, followed by the final coverage/provenance audit.
