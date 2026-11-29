# DialTrust: Requirements

Innodata AI Hackathon, Track 2 (Visual Problem and Model Evaluation).

## 1. Problem

Humans read analog gauges and dial meters in utilities and plants. A wrong reading becomes a wrong bill or a missed alarm. DialTrust generates synthetic gauge and meter images with answers that are correct by construction, verifies them with an independent classical reader, evaluates multimodal models on them, and reports where models succeed or fail and what the failures cost.

## 2. Scope and constraints

- C1. All images are synthetic. No real personal data or real customer meters.
- C2. Judges run the code in Docker. Automated repeatability outranks manual fixes. Seeds are pinned.
- C3. API keys are read only from environment variables. Keys are never written to disk, logs or cache.
- C4. Every metric, image, table and finding in the report is produced by the pipeline. No hand-entered numbers.
- C5. Every model used is declared in the docs, including which results came from recorded API responses and which from local baselines.

## 3. Functional requirements

### R1. Image families
- R1.1 Family A: single analog gauge. Scale types: linear, logarithmic, dual-scale (primary plus secondary units). Varying range, units, tick density, dial position and size, face colour.
- R1.2 Family B: multi-dial cumulative meter with 4 or 5 dials and alternating rotation directions. Each dial angle derives from one true value: `angle_k = frac(value / 10^k) * 360`, direction alternating. The carry rule must be meaningful.

### R2. Ground truth by construction
- R2.1 The renderer takes a parameter set (value, scale type, range, units, dial count, seed) and draws the image.
- R2.2 The answer key comes only from the parameters, never from a model or from the verifier.

### R3. Independent verifier
- R3.1 A classical OpenCV reader: locate the dial, detect the needle angle, map to value, apply the carry rule for meters.
- R3.2 The verifier must not import renderer code. A test enforces this by scanning imports.
- R3.3 The verifier receives only the image and the printed scale specification (what an operator knows about the gauge). It does not receive the value.
- R3.4 Accept an image only if the verifier agrees with the ground truth within a defined tolerance. Otherwise write the image to a rejection ledger with a reason code (for example `needle_not_found`, `ambiguous_needle`, `at_scale_limit`, `boundary_too_close`, `reading_disagrees`).

### R4. Determinacy
- R4.1 Reject images where more than one reading is defensible.
- R4.2 Keep a separate, labelled `carry-boundary` slice of deliberately hard cases. These are labelled in the manifest and reported separately.

### R5. Harness self-test (gate)
- R5.1 An oracle model reading the answer key must score 100%.
- R5.2 A random model must score near chance (bounds defined and justified in design).
- R5.3 The classical CV reader runs as a baseline model.
- R5.4 If a check fails, the run exits non-zero with a loud message before any real model is graded.

### R6. Variation (paired perturbation design)
- R6.1 For each base image, generate twins that change exactly one factor, each at 3 severity levels: glare, motion blur, perspective tilt, low light, needle occlusion, JPEG compression, background clutter, needle-near-boundary position.
- R6.2 The manifest records factor, level and the base image ID so failures can be attributed causally.
- R6.3 Also vary gauge type, scale, units and dial count.
- R6.4 Hash-based deduplication (exact hash plus perceptual hash) so variations are not near-duplicates.
- R6.5 Perturbed twins are re-verified. A twin the verifier cannot read is kept in the dataset only if its ground truth is still determinate (the factor is declared non-destructive) and is flagged `verifier_unreadable`. The design states this policy.

### R7. Questions
- R7.1 Q1: numeric reading with units.
- R7.2 Q2: for meters, the digit shown by dial k.
- R7.3 Q3: billing. Two meter photos (previous, current) plus a synthetic slab tariff table in the prompt. The model computes the bill.
- R7.4 Models return JSON `{reading, units, confidence}` with confidence in [0,1].

### R8. Evaluation
- R8.1 Model adapter interface. Implementations for the providers with available API keys, plus oracle, random and classical-CV baselines.
- R8.2 Scoring: exact and tolerance-based correctness. Error taxonomy: carry, rotation-direction, scale/unit, order-of-magnitude, other.
- R8.3 Metrics: accuracy per factor x severity (heatmap), per gauge type, per taxonomy class. Calibration (confidence vs accuracy, share of confident-and-wrong). Billing error in rupees and percent.
- R8.4 Statistical honesty: sample sizes and confidence intervals on every cell. Flag cells with too few samples.

### R9. Repeatability
- R9.1 `make demo` runs generate, verify, evaluate and report in Docker on a small default dataset.
- R9.2 The manifest is JSONL with image hashes.
- R9.3 Every model request and response is cached by hash.
- R9.4 `--replay` rebuilds the full report from recorded responses with no API keys.

### R10. Report
- R10.1 Static HTML and Markdown containing: dataset summary, verification statistics (accepted/rejected and why), self-test results, accuracy heatmaps, error taxonomy, calibration chart, billing impact, 5 concrete failure examples (image, model answer, ground truth), and honest limitations.
- R10.2 Findings text is generated from data, including areas where models do well.

### R11. Deliverables and layout
`dialtrust/` (renderer, perturb, verifier, questions, models, scoring, report), `datasets/`, `reports/`, `tests/`, `docs/TECHNICAL.md`, `README.md`, `Makefile`, `Dockerfile`, `demo/DEMO.md` (3-minute script including one image rejected by the verifier).

## 4. Acceptance criteria (per phase)

- P0: Docker image builds. Unit tests pass. Verifier agrees with ground truth on at least 95% of generated gauge images and every disagreement or rejection is in the ledger with a reason.
- P1: Meter verifier agrees on the accepted set. Carry-boundary slice exists and is labelled.
- P2: Manifest has factor, level and hashes. Dedupe removes injected duplicates (tested).
- P3: Self-test passes. A deliberately broken oracle makes it fail (tested).
- P4: Taxonomy, calibration and billing computed from recorded responses.
- P5: `--replay` produces identical report from cache without keys.
- P6: Docs and demo script reference real artifacts from the run.

## 5. Known external dependency

No provider API keys were present when this was written. Real-model results require the user to run the evaluation once with keys. That run populates the cache, which is then committed for `--replay`. Until then the report contains baseline results only and says so.
