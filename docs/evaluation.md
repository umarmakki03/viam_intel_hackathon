# Evaluation

Everything here was measured on the hackathon station on November 13 and 14, 2026. Times are local (New York).

## Inference latency

PatchCore through OpenVINO, per inference:

| Device | Mean | p99 |
|---|---|---|
| Intel Arc iGPU, f32 | 22.9 ms | 23.1 ms |
| CPU | 77.6 ms | 119.1 ms |
| NPU | did not compile | |

At f16 the GPU returned an anomaly map of all zeros, so the model runs at f32. Scoring one part, including the image transfer, takes about 0.1 to 0.2 s.

## Model versions

| Model | Data | Result |
|---|---|---|
| Whole frame PatchCore v1 | 102 normal frames (7 clean parts) and 101 anomalous frames (4 parts with blue marks, 2 rusty), sampled from 5,410 Day 1 captures at 412 mm | Image AUROC 0.998, F1 0.970, but the test frames were near duplicates of the training frames, so this was optimistic. Live frames scored far higher than training frames, and an empty table scored 0.96 under night lighting. Dropped. |
| Crop v1 | per part crops | Good small screws scored like defects in a live test (0.91) |
| Crop v2 | v1 plus 14 good and 5 defective small screw photos, with flips and rotations | See the comparison below |
| Crop v3 (final) | v2 plus 9 standing parts: 287 good crops, with 209 defective crops used only for validation and the threshold | Image AUROC 0.95, F1 0.96 |

### Crop v1 against v2, same saved test crops

| Part | Truth | v1 | v2 |
|---|---|---|---|
| Long socket screw | good | 0.270 | 0.431 |
| Small screw (repeat) | good | 0.918 | 0.565 |
| Blue zinc socket screw | good | 0.413 | 0.596 |
| Small screw | good | 0.910 | 0.629 |
| Small screw, side view, taped | defective | 0.771 | 0.574 |
| Small screw, top view, taped | defective | 0.629 | 0.611 |
| Long screw with a blue band | defective | 0.655 | 0.838 |

With v2 and two thresholds (good below 0.50, reject at 0.70 or above, hold in between), these 7 gave 1 correct good, 1 correct reject and 5 holds, with no wrong calls. A 1 to 2 mm tape mark on a small screw is only 1 to 2 px at 412 mm, and neither the model nor the colour check could separate it from a clean screw. The final version replaced the hold band with the rules in [design.md](design.md#the-decision).

## Colour check v2

Tested on the 203 labelled frames from Day 1 and every frame of the Day 2 capture sets before it went into the run loop. Rule: each part is normalised against the table around it; blue means hue 130 to 185, saturation 160 or more and blue minus red 60 or more, covering at least 3% of the part and 8 px.

| | Day 2 (Nov 14) | Day 1 (Nov 13) |
|---|---|---|
| Large taped parts | several caught in every frame; the taped pin and the taped anchors never caught | blue band pin 24 of 24 frames, lag screw 11 of 11 |
| Small screw with a blue head | every frame in 2 capture sets, 1 of 2 in another, none in 2 more | 2 of 23 frames |
| Blue washer | 1 of 4 frames | 9 of 21 frames |
| Clean parts wrongly flagged | short zinc socket screw 7 of 7 (strong blue zinc plating); all other clean parts 0 | short socket screw 7 of 11, hex nut 1 of 12, small nut 1 of 12, the rest 0 |

- **Root cause:** the Day 2 light shifted the tape from hue about 148 to about 140 to 145, into the zinc range, so colour alone could not separate a blue zinc screw from tape at 412 mm. The final rule looks for almost no red in each part.
- **Rust:** unusable under the Day 2 light. Warm reflections gave clean silver pins a rust fraction of 0.17 to 0.23, the same range as Day 1's rusty parts (0.13 to 0.30).
- **Hands:** a skin colour check caught only 1 of 15 hands, so hands are now rejected by height and by motion between frames.

## Head to head

Scoring only, no motion, on the same labelled parts ([photo](../results/head_to_head/parts.jpg), [per part scores](../results/head_to_head/scores.json)):

| Version | Correct |
|---|---|
| Final rules (colour first, crop score for lying parts only) | 5 of 6 |
| Earlier version (crop score for everything) | 3 of 6 |

Both missed a screw with tape on its head facing away from the camera.

## Full runs on November 14

- **3:18 PM, last full test before judging:** 7 parts, including a random object and a part added during the run. All 7 were picked and sorted in 2 min 13 s, and a part moved during the run was followed and kept its single log line. Summary in [results/runs/152056_summary.csv](../results/runs/152056_summary.csv), frames in `151851.jpg` and `152022.jpg`.
- **Pace in the last tests:** 6 to 7 parts in about 2 min 10 to 20 s, about 17 to 21 s per part, and the first arm motion about 2 to 5 s after a part is seen (roughly 0.5 s to confirm the scene is still, 0.8 s to survey, then scoring and motion planning).

## Files in results

- `results/runs/<HHMMSS>_summary.csv`: one row per part with slot, item, decision, score, colour, length in mm, pose and outcome. `<HHMMSS>.jpg` files are annotated frames. Earlier runs in the afternoon used earlier versions of the rules, and `150050` was a dry run.
- `results/logs/sort_log_<HHMM>.csv`: the decision logs, named by the time of their first line, with item, decision, confidence, `seen_at` and `timestamp`.
