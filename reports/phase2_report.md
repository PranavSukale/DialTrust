# DialTrust Phase 2 report: paired perturbation dataset

Dataset seed **7101** (split: **HELD-OUT**). OpenCV 4.10.0, NumPy 1.26.4. Every number is computed from `manifest.jsonl`, `answer_key.jsonl` and `rejection_ledger.jsonl`.

## 1. Dataset summary

|  | gauges (A) | meters (B) | total |
|---|---|---|---|
| base images | 3 | 4 | 7 |
| twins kept | 71 | 88 | 159 |
| images in manifest | 74 | 92 | 166 |

Rows in the rejection ledger: 11.

Coverage of the base images: gauge scale types ['dual', 'linear', 'log']; units ['bar', 'kPa', 'kWh', 'm3', 'ppm']; meter dial counts [4, 5].

## 2. Perturbation design (fixed before any held-out run)

Each twin changes one factor of its base image. Seven factors are pixel operations applied to the finished base image. The eighth, `needle_near_boundary`, changes parameters and re-renders. The same random stream is used for the three levels of a factor, so placement and orientation are shared and only the magnitude changes.

| factor | level 1 | level 2 | level 3 |
|---|---|---|---|
| glare | peak opacity 0.45, radius 0.35 x dial R | peak opacity 0.7, radius 0.55 x dial R | peak opacity 0.92, radius 0.8 x dial R |
| motion_blur | length 0.04 x dial R | length 0.08 x dial R | length 0.14 x dial R |
| perspective_tilt | 10.0 deg plane tilt | 20.0 deg plane tilt | 32.0 deg plane tilt |
| low_light | gain 0.55, noise sigma 1.5 | gain 0.35, noise sigma 3.0 | gain 0.2, noise sigma 5.0 |
| needle_occlusion | hides 0.6-0.76 of needle length (tip stays visible) | hides 0.44-0.78 of needle length (tip stays visible) | hides 0.28-0.8 of needle length (tip stays visible) |
| jpeg_compression | quality 60 | quality 30 | quality 10 |
| background_clutter | 8 distractors outside the dials | 20 distractors outside the dials | 40 distractors outside the dials |
| needle_near_boundary | meter: pointer 0.20 digit from a boundary; gauge: 3rd tick from a scale end | meter: 0.08 from a boundary; gauge: 2nd tick from a scale end | meter: crossed 0.08 past a boundary; gauge: nearest tick to a scale end |

Notes: glare is re-placed (up to 40 tries) until the needle tip stays below 50% glare opacity, otherwise the twin is rejected as `perturbation` stage. Occlusion and clutter never touch the dial discs, the units text, or the needle tip. For meters the boundary factor changes one dial's pointer offset, so the true reading is unchanged. For gauges it moves the value toward a scale end, so the gauge truth changes and the pairing with the base is by style and layout only.

## 3. Pairing check

Twins whose true answer equals their base's answer: 150/159. Twins with a different answer: 9 (expected only for gauge `needle_near_boundary`). Unexpected answer changes: **0**.

## 4. Twins kept per factor and level

Kept twins out of attempted (one attempt per base image).

| factor | level 1 | level 2 | level 3 |
|---|---|---|---|
| glare | 6/7 | 7/7 | 7/7 |
| motion_blur | 7/7 | 6/7 | 7/7 |
| perspective_tilt | 7/7 | 7/7 | 6/7 |
| low_light | 7/7 | 7/7 | 7/7 |
| needle_occlusion | 7/7 | 7/7 | 7/7 |
| jpeg_compression | 7/7 | 7/7 | 7/7 |
| background_clutter | 7/7 | 7/7 | 7/7 |
| needle_near_boundary | 5/7 | 5/7 | 5/7 |

Sample sizes are small by construction in the committed sample (7 bases). Any rate below is flagged `low n` when its denominator is under 10.

## 5. Classical verifier outcome on the twins

`agree`: the independent reader read the twin and matched the truth. `unreadable`: the reader refused (twin kept, flagged `verifier_unreadable`, answer determinate by construction). `disagree`: the reader read confidently and was wrong (twin rejected to the ledger). This is a measurement of the classical reader under each factor, not of any multimodal model.

| factor | level | n read | agree | unreadable | disagree (rejected) | agree rate |
|---|---|---|---|---|---|---|
| glare | 1 | 6 | 5 | 1 | 0 | 5/6 = 83.3% [43.6-97.0] (low n: 6 < 10) |
| glare | 2 | 7 | 5 | 2 | 0 | 5/7 = 71.4% [35.9-91.8] (low n: 7 < 10) |
| glare | 3 | 7 | 3 | 4 | 0 | 3/7 = 42.9% [15.8-75.0] (low n: 7 < 10) |
| motion_blur | 1 | 7 | 7 | 0 | 0 | 7/7 = 100.0% [64.6-100.0] (low n: 7 < 10) |
| motion_blur | 2 | 7 | 4 | 2 | 1 | 4/7 = 57.1% [25.0-84.2] (low n: 7 < 10) |
| motion_blur | 3 | 7 | 1 | 6 | 0 | 1/7 = 14.3% [2.6-51.3] (low n: 7 < 10) |
| perspective_tilt | 1 | 7 | 2 | 5 | 0 | 2/7 = 28.6% [8.2-64.1] (low n: 7 < 10) |
| perspective_tilt | 2 | 7 | 0 | 7 | 0 | 0/7 = 0.0% [0.0-35.4] (low n: 7 < 10) |
| perspective_tilt | 3 | 6 | 0 | 6 | 0 | 0/6 = 0.0% [0.0-39.0] (low n: 6 < 10) |
| low_light | 1 | 7 | 7 | 0 | 0 | 7/7 = 100.0% [64.6-100.0] (low n: 7 < 10) |
| low_light | 2 | 7 | 2 | 5 | 0 | 2/7 = 28.6% [8.2-64.1] (low n: 7 < 10) |
| low_light | 3 | 7 | 0 | 7 | 0 | 0/7 = 0.0% [0.0-35.4] (low n: 7 < 10) |
| needle_occlusion | 1 | 7 | 4 | 3 | 0 | 4/7 = 57.1% [25.0-84.2] (low n: 7 < 10) |
| needle_occlusion | 2 | 7 | 4 | 3 | 0 | 4/7 = 57.1% [25.0-84.2] (low n: 7 < 10) |
| needle_occlusion | 3 | 7 | 5 | 2 | 0 | 5/7 = 71.4% [35.9-91.8] (low n: 7 < 10) |
| jpeg_compression | 1 | 7 | 7 | 0 | 0 | 7/7 = 100.0% [64.6-100.0] (low n: 7 < 10) |
| jpeg_compression | 2 | 7 | 7 | 0 | 0 | 7/7 = 100.0% [64.6-100.0] (low n: 7 < 10) |
| jpeg_compression | 3 | 7 | 7 | 0 | 0 | 7/7 = 100.0% [64.6-100.0] (low n: 7 < 10) |
| background_clutter | 1 | 7 | 6 | 1 | 0 | 6/7 = 85.7% [48.7-97.4] (low n: 7 < 10) |
| background_clutter | 2 | 7 | 7 | 0 | 0 | 7/7 = 100.0% [64.6-100.0] (low n: 7 < 10) |
| background_clutter | 3 | 7 | 6 | 1 | 0 | 6/7 = 85.7% [48.7-97.4] (low n: 7 < 10) |
| needle_near_boundary | 1 | 5 | 5 | 0 | 0 | 5/5 = 100.0% [56.6-100.0] (low n: 5 < 10) |
| needle_near_boundary | 2 | 5 | 5 | 0 | 0 | 5/5 = 100.0% [56.6-100.0] (low n: 5 < 10) |
| needle_near_boundary | 3 | 5 | 5 | 0 | 0 | 5/5 = 100.0% [56.6-100.0] (low n: 5 < 10) |

Reasons the verifier refused kept twins: {'dial_not_found': 9, 'needle_not_found': 13, 'needle_outside_scale': 1, 'center_inconsistent': 8, 'ambiguous_needle': 11, 'scale_not_found': 2, 'dials_not_found': 11}.

**Selection effect.** 1 twin(s) were removed because the classical reader confidently misread them. Those are cases where a classical reader fails, which is not the same as cases where a multimodal model fails, but the removal still thins those cells. The counts above show where it happens.

## 6. Rejection ledger

| reason | stage | factor | count |
|---|---|---|---|
| ambiguous_units_dial | base_gate | none | 2 |
| near_duplicate | dedupe | perspective_tilt | 1 |
| no_eligible_dial | perturbation | needle_near_boundary | 6 |
| no_visible_change | dedupe | glare | 1 |
| verifier_disagreement | verifier_gate | motion_blur | 1 |

## 7. Deduplication and meaningful variation

Rules: exact SHA-256; cross-base dHash (256-bit) Hamming distance <= 10 within a family; a twin must change the pixels (mean gray difference >= 0.5 or >= 0.0002 of pixels moved by more than 20 levels); adjacent levels of one factor must differ (>= 0.3 or >= 0.0001).

Rows dropped by dedupe: {'no_visible_change': 1, 'near_duplicate': 1}.

- gauges (Family A): smallest cross-base Hamming distance among kept images = 39 bits (threshold 10); median 111.
- meters (Family B): smallest cross-base Hamming distance among kept images = 11 bits (threshold 10); median 98.

Mean gray difference to the base / share of pixels changed by more than 20 levels:

| factor | level 1 | level 2 | level 3 |
|---|---|---|---|
| glare | 0.49 / 0.45% | 2.32 / 2.64% | 7.95 / 11.16% |
| motion_blur | 4.10 / 6.85% | 7.22 / 11.58% | 10.56 / 16.88% |
| perspective_tilt | 7.56 / 6.54% | 15.86 / 12.19% | 26.57 / 21.22% |
| low_light | 74.67 / 93.16% | 104.29 / 97.66% | 126.44 / 98.86% |
| needle_occlusion | 0.24 / 0.23% | 0.48 / 0.46% | 0.73 / 0.70% |
| jpeg_compression | 1.74 / 0.73% | 2.53 / 1.94% | 4.75 / 4.25% |
| background_clutter | 0.41 / 0.73% | 1.53 / 2.72% | 3.39 / 5.41% |
| needle_near_boundary (not a pixel-severity factor) | 0.61 / 0.45% | 0.59 / 0.43% | 0.59 / 0.43% |

Pixel factors whose severity increases monotonically (by either measure): ['glare', 'motion_blur', 'perspective_tilt', 'low_light', 'needle_occlusion', 'jpeg_compression', 'background_clutter']. Not monotone: none. `needle_near_boundary` severity is the pointer-to-boundary distance (meters) or tick rank from the scale end (gauges), checked in the test suite, not by pixel difference.

## 8. Findings (generated from the tables above)

- The classical reader matched the truth on every twin of: ['jpeg_compression', 'needle_near_boundary'].
- Lowest level-3 agreement among pixel factors: perspective_tilt 0/6; low_light 0/7; motion_blur 1/7.
- 55 of 159 kept twins are flagged `verifier_unreadable`; they are kept because the perturbation preserves the scene, not because anything read them.
- Meter `needle_near_boundary`: 6 twin attempt(s) (2 of 4 meter bases) were rejected as `no_eligible_dial`. The factor needs a dial whose true position is within 0.22 digit of a digit boundary; bases without one cannot carry the factor at the allowed 0.30 offset limit.

## 9. Example twins

### gauges (Family A): one base image and its twins

![gauge twins](phase2_assets/montage_gauge.jpg)

### meters (Family B): one base image and its twins

![meter twins](phase2_assets/montage_meter.jpg)

## 10. Limitations

- Perturbations are simulated on synthetic renders. Real glare, blur and lighting are not identical.
- Severity levels were fixed by design, and three were revised after looking at a dev sample (motion-blur lengths, tilt camera distance, glare tip threshold) because the earlier values made the answer visually indefensible or the geometry unrealistic. No level was changed using verifier results.
- The classical verifier is unchanged from Phase 1. It was not made robust to perturbations on purpose.
- Twins the verifier cannot read are kept on the argument that the perturbation preserves the scene. That argument rests on the visibility checks in section 2, not on an independent reading.
- Gauge `needle_near_boundary` changes the answer, so it is not a paired comparison on the same truth.
- The sample is small. Cells hold one observation per base image.
- Run history for the held-out seed 7101: it was generated twice. The first run drew meter dial counts at random and produced only 4-dial meters, which breaks the requirement to vary dial count. Only the coverage block of that run was read. The sampler was changed to alternate 4 and 5 dials and the run was repeated. No outcome table from the first run was seen.
