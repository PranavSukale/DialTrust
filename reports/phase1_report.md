# DialTrust Phase 1 report: multi-dial meter (Family B)

Dataset seed **7007** (split: **HELD-OUT**). Candidates: 300, boundary share requested: 0.3. OpenCV 4.10.0, NumPy 1.26.4.

Contract: `docs/meter_spec.md`. Every number below is computed from `audit_candidates.jsonl`, `answer_key.jsonl` and `rejection_ledger.jsonl` in the dataset folder.

## 1. Candidates, acceptance and rejection

| slice | candidates | accepted | rejected | rejection rate |
|---|---|---|---|---|
| normal | 210 | 162 | 48 | 22.9% |
| carry_boundary | 90 | 71 | 19 | 21.1% |
| all | 300 | 233 | 67 | 22.3% |

Rejections by reason (stage 1 = determinacy rules on true parameters, stage 2 = verifier on pixels):

| reason | stage | normal | carry_boundary |
|---|---|---|---|
| ambiguous_units_dial | stage 1 | 46 | 19 |
| ambiguous_units_dial | stage 2 | 2 | 0 |

- `margin_too_small`: 0 occurrences in this run.
- `verifier_disagreement`: 0 occurrences in this run.

## 2. Pre-gate verifier agreement with ground truth

Population: candidates that passed the stage-1 determinacy rules and for which the carry-aware verifier returned a reading with `ok` status. The agreement gate has not been applied, so this is the verifier's raw accuracy. All three readers use the same pointer measurement on the same pixels.

**normal**: n = 162 images

| reader | full reading | per-dial digit |
|---|---|---|
| carry-aware (resolved) | 162/162 = 100.0% [97.7-100.0] | 723/723 = 100.0% [99.5-100.0] |
| carry rule, raw lower pointer | 160/162 = 98.8% [95.6-99.7] | 721/723 = 99.7% [99.0-99.9] |
| naive floor(e_k) | 140/162 = 86.4% [80.3-90.9] | 699/723 = 96.7% [95.1-97.8] |

**carry_boundary**: n = 71 images

| reader | full reading | per-dial digit |
|---|---|---|
| carry-aware (resolved) | 71/71 = 100.0% [94.9-100.0] | 323/323 = 100.0% [98.8-100.0] |
| carry rule, raw lower pointer | 51/71 = 71.8% [60.5-81.0] | 302/323 = 93.5% [90.3-95.7] |
| naive floor(e_k) | 0/71 = 0.0% [0.0-5.1] | 233/323 = 72.1% [67.0-76.7] |

End-to-end (stricter): stage-1 survivors where the carry-aware reader returned an `ok` reading AND it matched truth. Verifier-side rejections count as misses here.

| slice | carry-aware, end to end |
|---|---|
| normal | 162/164 = 98.8% [95.7-99.7] |
| carry_boundary | 71/71 = 100.0% [94.9-100.0] |

## 3. Needle angle error (measured vs true pointer angle)

| slice | dials measured | mean (deg) | p95 (deg) | max (deg) |
|---|---|---|---|---|
| normal | 732 | 0.137 | 0.337 | 0.599 |
| carry_boundary | 323 | 0.137 | 0.323 | 0.547 |
| all | 1055 | 0.137 | 0.334 | 0.599 |

One digit step is 36 degrees, so the decision boundary lies 18 degrees from a digit centre.

## 4. Is the carry-boundary slice really carry-sensitive?

| reader | full reading | digit on the boundary dial |
|---|---|---|
| carry-aware (resolved) | 71/71 = 100.0% [94.9-100.0] | 71/71 = 100.0% [94.9-100.0] |
| carry rule, raw lower pointer | 51/71 = 71.8% [60.5-81.0] | 60/71 = 84.5% [74.3-91.1] |
| naive floor(e_k) | 0/71 = 0.0% [0.0-5.1] | 0/71 = 0.0% [0.0-5.1] |

Naive-reader full-reading error rate: 13.6% on the normal slice (22/162) and 100.0% on the boundary slice (71/71). Naive errors also occur on the normal slice, where V is not chosen to sit near a carry.

The raw-pointer carry rule failed on 22 images over both slices (20 boundary, 2 normal). Wrong digits by dial: k=2: 5, k=3: 12, k=4: 6. Dial k=1 cannot fail this way because the units pointer has no offset and never wraps; failures at k >= 2 come from a lower pointer that crossed 12 o'clock (spec section 5).

**Check** (carry-aware minus naive full-reading agreement on the boundary slice must be at least 50 points and carry-aware must be at least 99%): gap = 100.0 points, carry-aware = 100.0%. Result: **PASS**.

## 5. Disagreements and verifier-side rejections

Verifier-vs-truth disagreements (gate rejections): **none**.

Verifier-side rejections (the verifier refused to read; image kept in `rejected/`):

| image id | slice | reason | true units margin | measured units margin |
|---|---|---|---|---|
| a2fcaebcd6fce046 | normal | ambiguous_units_dial | 0.120 | 0.115 |
| ccc7a19dc68f220f | normal | ambiguous_units_dial | 0.121 | 0.118 |

The units-dial rule rejects below 0.12. These images passed it on the true parameters and failed it on the measured pointer, so the verifier refused them. Both margins are listed.

Re-verification of the written dataset from disk (`verify` command): carry-aware agreement 233/233, SHA-256 mismatches 0.

## 6. Example images

### normal: `fbdc6b5a0feed00a`

![fbdc6b5a0feed00a](phase1_assets/fbdc6b5a0feed00a.png)

|  | value | digits (k=0 first) |
|---|---|---|
| ground truth | 1105 | [5, 0, 1, 1] |
| carry-aware reader | 1105 | [5, 0, 1, 1] |
| naive reader | 1105 | [5, 0, 1, 1] |
| pointer positions e_k (true) |  | [5.38, 0.6, 1.08, 1.04] |

### normal: `3b9943ce9d733a0d`

![3b9943ce9d733a0d](phase1_assets/3b9943ce9d733a0d.png)

|  | value | digits (k=0 first) |
|---|---|---|
| ground truth | 506 | [6, 0, 5, 0] |
| carry-aware reader | 506 | [6, 0, 5, 0] |
| naive reader | 506 | [6, 0, 5, 0] |
| pointer positions e_k (true) |  | [6.84, 0.66, 5.01, 0.45] |

### carry_boundary: `649306018e42e974`

![649306018e42e974](phase1_assets/649306018e42e974.png)

Designed carry boundary, boundary dial k=4 (before).

|  | value | digits (k=0 first) |
|---|---|---|
| ground truth | 19998 | [8, 9, 9, 9, 1] |
| carry-aware reader | 19998 | [8, 9, 9, 9, 1] |
| naive reader | 29098 | [8, 9, 0, 9, 2] |
| pointer positions e_k (true) |  | [8.35, 9.88, 0.06, 9.94, 2.07] |

### carry_boundary: `dcde56bda038c428`

![dcde56bda038c428](phase1_assets/dcde56bda038c428.png)

Designed carry boundary, boundary dial k=2 (before).

|  | value | digits (k=0 first) |
|---|---|---|
| ground truth | 3997 | [7, 9, 9, 3, 0] |
| carry-aware reader | 3997 | [7, 9, 9, 3, 0] |
| naive reader | 3097 | [7, 9, 0, 3, 0] |
| pointer positions e_k (true) |  | [7.35, 9.64, 0.05, 3.99, 0.49] |

## 7. Phase 1 findings and limitations

### Findings (generated from the numbers above)

- The carry-aware verifier matched the true digits on 233/233 = 100.0% [98.4-100.0] of readable, determinate images (pre-gate).
- On the boundary slice the naive reader matched 0/71 = 0.0% [0.0-5.1] and the carry-aware reader 71/71 = 100.0% [94.9-100.0]. The carry check is PASS.
- The reader that applies the carry rule to the raw lower pointer matched 51/71 = 71.8% [60.5-81.0] on the boundary slice. It is the literal formula from the spec. Compare with the resolved form to see the wrap effect.
- Rejections: 65 by the determinacy rules on true parameters (stage 1) and 2 by the verifier on pixels (stage 2). Stage-1 survivors read end to end: 233/235.
- The raw-pointer carry rule made digit errors at dials: k=2: 5, k=3: 12, k=4: 6.
- Rejection rate 22.3% (67/300); reasons: {'ambiguous_units_dial': 67}.

### Limitations

- All images are clean synthetic renders. No glare, blur, tilt or clutter yet (Phase 2).
- The verifier assumes the spec's direction convention (rightmost dial clockwise, alternating). It does not read the digit labels, so a meter that breaks the convention would be misread.
- Dial localisation uses Hough circles plus edge support and an equal-pitch assumption. It was tuned on dev seeds (100-999). Held-out seeds (7000-7999) were not used for tuning.
- The needle must contrast with the dial face (colour distance threshold in BGR). Low-contrast needles would be missed.
- The boundary slice is designed by the generator. Its rate of occurrence in real meters is not estimated here.
- The stage-1 `margin_too_small` rule cannot fire on generator output when offsets obey their limits (margin is 0.5 - |delta| >= 0.2). It remains as a guard.
- Q2 on boundary images always asks about the boundary dial. Q2 position on normal images is uniform.
