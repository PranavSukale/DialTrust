# DialTrust: Design

## 1. Data flow

```
sampler -> params (JSON) -> renderer -> base image
                                  |-> perturb (one factor, 3 levels) -> twins
images -> dedupe (sha256 + dHash) -> verifier (independent) -> accepted / rejection ledger
accepted -> manifest.jsonl -> questions -> model adapters (cached) -> scoring -> report
```

Ground truth lives in the manifest and comes from `params`. The verifier never sees it. The harness compares the verifier's reading with it.

## 2. Conventions

- Screen angle `theta` is measured clockwise from 12 o'clock, in degrees. Pixel position: `x = cx + r sin(theta)`, `y = cy - r cos(theta)`.
- Fixed-seed RNG: `numpy.random.default_rng(seed)`. Every image has its own seed derived from the dataset seed and its index.
- Images are PNG (lossless) unless the factor is JPEG compression.

## 3. Family A: gauge

Sweep is 270 degrees, from -135 to +135 degrees. Fraction `f` of the scale maps to `theta = -135 + 270 f`.

| Scale | Mapping |
|---|---|
| linear | `f = (v - vmin)/(vmax - vmin)` |
| log | `f = log10(v/vmin) / log10(vmax/vmin)`, labelled at decades, minor ticks at 2..9 |
| dual | primary linear scale on the outer ring, secondary scale (other unit, conversion factor) on an inner ring. The question asks for the primary scale. |

Truth values are quantised to a minor division (linear) or an integer mantissa 1..9 times a power of ten (log). The needle sits on a tick, so "exact" is well defined. Tolerance-based scoring covers off-tick answers.

Geometry (fractions of bezel radius R): ticks 0.72-0.86, primary labels at 0.60, secondary labels at 0.40, needle length 0.66 (red, tapered, with hub and short tail), units text in the bottom gap. Seed varies dial centre, radius, face colour, bezel width, tick density, units and range.

Needle colour is fixed red. This is a stated assumption: the classical verifier locates the needle by colour. It is also a limitation (documented).

## 4. Family B: meter (Phase 1)

Digits d_k = floor(value / 10^k) mod 10 for k=0..n-1. Dial k angle = `frac(value / 10^k) * 360`, direction alternating (k even clockwise, k odd counter-clockwise). Lower dials rotate continuously, so a dial pointing between two digits is determined by the next lower dial (the carry rule). The verifier reads from the lowest dial up: the digit on dial k is `floor(frac_k * 10)`, corrected using dial k-1's fraction when dial k's fraction is near a digit boundary.

Carry-boundary slice: values where `frac(value/10^(k-1))` is within a margin of 0 or 1 so the carry decision is hard. Labelled `slice=carry_boundary`.

## 5. Verifier (independent reader)

Package `dialtrust/verifier/`. It must not import `dialtrust.renderer`. `tests/test_verifier_independence.py` parses its AST and fails on that import. It does not share constants either. The only shared knowledge is the printed scale spec (`scale_type`, `vmin`, `vmax`), passed as a plain dict. This stands in for what an operator knows from the gauge label.

Gauge reader steps:
1. Dial locator: Otsu threshold, largest near-circular dark contour gives bezel centre and radius R.
2. Hub: red mask, morphological opening with a kernel wider than the needle leaves the hub. Its centroid is the pivot. Reject (`center_inconsistent`) if it is more than 3% of R from the bezel centre.
3. Scale ends: sample a ring at r = 0.80-0.86 R in polar form, find dark tick runs, find the largest angular gap (the bottom gap). The first and last tick centres bound the sweep. This gives the angle-to-fraction map from the image rather than from hard-coded angles.
4. Needle: red pixels between 0.25R and 0.85R. Circular mean of their angles. Reject `needle_not_found` (too few pixels) or `ambiguous_needle` (angular spread above threshold or more than one connected component).
5. Map to value with the scale spec (linear or log; dual uses the outer scale).
6. Determinacy: reject `at_scale_limit` if f is within 0.015 of 0 or 1 (needle resting on the stop).

Agreement tolerance: `|f_read - f_true| <= 0.008` (about 2.2 degrees of needle). Truth quantisation guarantees the nearest tick is unique under this tolerance.

## 6. Perturbation engine (Phase 2)

Eight factors at 3 severities. Each twin changes only one factor relative to its base, with a fixed seed. Manifest fields: `image_id, base_id, factor, level, family, scale_type, units, dial_count, slice, params, sha256, phash, verified, verifier_reading, reject_reason`. "Needle near boundary" shifts the true value toward the ends or carry boundary (a parameter change, rendered fresh). Policy for unreadable twins is in requirements R6.5.

## 7. Models and harness (Phase 3)

`ModelAdapter.predict(image_paths, prompt, meta) -> RawResponse`. Adapters: oracle (reads answer key), random, classical CV, and API adapters per available key (OpenAI, Anthropic, Gemini; env vars `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`). A caching wrapper stores request hash (model id, prompt, image sha256, params) to response JSON under `cache/`. Replay mode uses only the cache and fails clearly if a request is missing.

Self-test gate: oracle accuracy must be exactly 100%. Random accuracy must lie below an upper bound derived from the scoring tolerance: with tolerance t and uniform-over-range answers the chance rate is about `2t`, so the check is accuracy <= 3 x expected chance + 5 points on at least 50 items. Classical CV must meet its Phase 0/1 agreement floor. A failure exits with code 2.

## 8. Scoring (Phase 4)

Correct-exact, correct-within-tolerance (Q1 tolerance: 2% of span for gauges). Taxonomy decision order: unit/scale mismatch, order of magnitude (ratio near a power of ten), carry (digit-level off-by-one with lower dial near boundary), rotation direction (answer matches the reversed-direction reading), other. Wilson 95% intervals. Cells with n < 10 are flagged. Calibration: bins of confidence, share of answers with confidence >= 0.8 that are wrong. Billing: slab tariff with a seeded synthetic table in rupees; error is `|bill_model - bill_true|` in rupees and percent.

## 9. Report (Phase 5)

Python builds Markdown and a self-contained HTML (charts as inline PNG via matplotlib, base64). Findings sentences are templated from computed numbers, with a "where models do well" section chosen from the highest-accuracy cells above the sample-size floor.

## 10. Tooling decisions

- Python 3.11 in Docker, `opencv-python-headless`, `numpy`, `matplotlib`, `pytest`. Drawing uses OpenCV only (no PIL) to keep dependencies small.
- Windows host has no `make`. The Makefile is thin and each target is a single `python -m dialtrust.cli ...` or `docker` call, so it can be verified directly.
- Image-gen defaults small enough for `make demo` to finish in a few minutes.

## 11. Risks

- Verifier shares colour assumptions with the renderer's style (red needle). Disclosed.
- Heavy perturbations can make the verifier fail on valid images. They are labelled, not silently dropped.
- Real-model results depend on API keys (requirements section 5).


## 12. Phase 2 as built: perturbation engine, manifest, dedupe

- Seven pixel factors (glare, motion blur, perspective tilt, low light, needle occlusion, JPEG, clutter) are applied to the finished base image. The eighth, `needle_near_boundary`, changes parameters and re-renders (meters: one dial's offset, true value unchanged; gauges: value moves toward a scale end, truth changes).
- Three levels per factor. The three levels share one random stream, so only magnitude changes. Level tables live in `dialtrust/perturb/ops.py`.
- Determinacy guards: glare must leave the needle tip below 50% opacity (40 placement tries, else rejected); occlusion hides at most 80% of the needle and never the tip; clutter never touches dial discs or the units text.
- Severity revisions made from a dev sample before any held-out run: blur lengths (0.04/0.08/0.14 of dial radius), tilt camera distance (3x image size), glare tip threshold. None used verifier results.
- Twin acceptance follows R6.5: unreadable twins are kept and flagged `verifier_unreadable`; confident misreads are rejected to the ledger. The report lists per factor and level how many were removed this way.
- Dedupe: exact SHA-256; cross-base dHash (256 bit, Hamming <= 10, same family); twin must visibly differ from its base (mean gray difference or share of changed pixels); adjacent levels must differ. Every drop is a ledger row.
- Bases are stratified: gauge scale types cycle linear/log/dual; meter dial counts alternate 4 and 5.
- Files: `manifest.jsonl` (public metadata, hashes, factor, level), `answer_key.jsonl`, `questions.jsonl`, `rejection_ledger.jsonl`, `summary.json`.
