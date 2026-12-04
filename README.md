# DialTrust

**Innodata AI Hackathon · Track 2 (Visual Problem & Model Evaluation)**

---

## What it is

Utilities and industrial plants rely on people reading analog gauges and dial meters from photos. A single misread becomes a wrong invoice or a missed alarm. DialTrust is a reproducible benchmark pipeline that:

1. **Generates** synthetic gauge and meter images whose answers are correct by mathematical construction — the renderer draws from a parameter set, and the answer key comes from those parameters, never from a model.
2. **Verifies** every image independently using a classical CV reader that shares no code with the renderer, then rejects or accepts it into a labelled dataset with a reason.
3. **Stress-tests** each image with eight degradation factors at three severity levels and tracks which factor caused each failure.
4. **Evaluates** multimodal language models through a self-testing harness, scores their answers with a seven-class error taxonomy, measures calibration, and propagates reading errors into a billing calculation.

---

## The core problem in one picture

```
Real world:            Photo → human → reading → bill / alarm
                                           ↑
                                    this step fails silently
DialTrust:
  Params ──► renderer ──► PNG ──► verifier (no shared code) ──► accepted / rejected
    │                                                                      │
    ▼                                                               manifest ledger
  answer key (locked before any model sees an image)
    │
    ▼
  Model under test  ◄── pixels + prompt only
    │
    ▼
  Scorer ──► taxonomy class + calibration + billing error in rupees
```

The ground truth is locked before the first pixel is drawn. The verifier's independence is enforced by a test that scans AST imports and fails the build if it ever touches the renderer.

---

## Project structure

```
dialtrust/
├── renderer/           # Image generators
│   ├── gauge.py        # Family A: linear, log, dual-scale gauges (OpenCV only)
│   ├── meter.py        # Family B: 4–5 dial cumulative meters with alternating rotation
│   └── params.py       # Deterministic sampler — GaugeParams, MeterParams
│
├── verifier/           # Independent classical CV readers (no shared code with renderer)
│   ├── gauge_reader.py # Hough + red-mask + polar tick scan → needle angle → value
│   ├── meter_reader.py # Hough circles + face colour → needle angle → carry-rule decoder
│   └── scale.py        # Fraction ↔ value mapping, agreement tolerance constant
│
├── perturb/            # Single-factor perturbation engine
│   ├── ops.py          # 7 pixel factors × 3 severity levels
│   ├── boundary.py     # 8th factor: needle near a scale/carry boundary
│   └── dedupe.py       # SHA-256 exact + 256-bit dHash perceptual deduplication
│
├── models/             # Adapter interface and all models
│   ├── base.py         # ModelAdapter ABC, Request, RawResponse, tolerant JSON parser
│   ├── baselines.py    # oracle, anti-oracle, random, classical CV
│   ├── api.py          # OpenAI / Anthropic / Gemini (key from env var, cached, replay-able)
│   └── cache.py        # Hash-keyed request/response cache; API key never stored
│
├── scoring/            # All scoring logic
│   ├── basic.py        # Correctness rules, Wilson CI, analytic chance probability
│   ├── taxonomy.py     # 7-class error taxonomy
│   ├── calibration.py  # ECE, high-confidence-wrong rate
│   ├── billing.py      # Seeded slab tariff, Q3 billing scorer, meter-pair builder
│   ├── phase4.py       # Orchestrator: enriches results with all scoring dimensions
│   └── stats.py        # Wilson CI, fmt_rate, MIN_CELL_N flag
│
├── questions/          # Prompt builders (Q1 reading, Q2 single digit, Q3 billing)
├── report/             # Phase 1–5 report generators (Markdown + embedded PNG charts)
│
├── pipeline.py         # Family A: generate → verify → manifest
├── meter_pipeline.py   # Family B: generate → verify → manifest
├── dataset_pipeline.py # Phase 2: gated bases → twins → dedupe → files
├── harness.py          # Load items, run adapter, score, summarise
├── selftest.py         # 6-check gate that must pass before any model is graded
├── evaluate.py         # Orchestrator: gate → pre-flight → run → cache results
└── cli.py              # `python -m dialtrust.cli <subcommand>`

datasets/
├── phase0/             # 59 gauge images (Phase 0, seed 7)
├── meters_v1/          # 233 meter images (Phase 1, seed 7007)
└── perturbed_v1/       # 166 images: 7 bases × 8 factors × 3 levels (Phase 2, seed 7101)

reports/
├── phase1_report.md    # Meter verifier agreement + carry-sensitivity proof
├── phase2_report.md    # Perturbation design, verifier outcomes, dedupe stats
├── phase3_report.md    # Self-test results + baseline accuracy
├── phase3_results/     # selftest.json, summary.json, results.jsonl
├── phase4_report.md    # Taxonomy, heatmap charts, calibration, billing
└── phase4_results/     # enriched_results.jsonl, heatmap.json, calibration.json, billing.json

demo/DEMO.md            # 3-minute walkthrough script with terminal commands
docs/TECHNICAL.md       # Design decisions, assumptions, models declared, API key guide
tests/                  # 164 pytest tests; all pass in Docker
Dockerfile              # python:3.11-slim + pinned deps
Makefile                # build / test / gen-* / evaluate / score-phase4 / report-* / demo
requirements.txt        # opencv-python-headless, numpy, matplotlib, pytest, hypothesis
```

---

## Image families

### Family A — single analog gauge

| Scale type | What varies | Example units |
|---|---|---|
| **Linear** | Range, major/minor division counts, face colour, tick density | bar, psi, °C, V, kPa |
| **Logarithmic** | Decades (2–3), mantissa labels at 2–9× each decade | ppm, lux, kΩ, mbar |
| **Dual-scale** | Same needle, outer scale + inner ring in a converted unit | kPa/psi, °C/°F, bar/psi |

The needle is always red. The verifier locates it by colour. This is a stated limitation.

### Family B — multi-dial cumulative meter

4 or 5 dials. The rightmost dial rotates clockwise; each dial to its left alternates direction.

```
pointer position  p_k  = (V / 10^k) mod 10
screen angle      θ_k  = ±36° × p_k        (+ clockwise, – counter-clockwise)
true digit        d_k  = floor(V / 10^k) mod 10
```

Gear-lag offsets `δ_k` shift each pointer independently of the true digit. The carry rule recovers `d_k` despite the offset. The naive reader `d_k = floor(e_k)` is 0% accurate on the carry-boundary slice by design — this is the proof that the boundary slice is genuinely carry-sensitive.

---

## Verification chain

```
Params ──► renderer ──► PNG ──► verifier (pixels only) ──► agreement check
  │                                                               │
  ▼                                                           yes → manifest
answer key (locked)                                          no  → rejection ledger + reason
```

The verifier imports nothing from the renderer. A pytest test scans its AST imports and fails if that rule is broken. The verifier receives only the image and the printed scale spec (what an operator reads from the dial label — no value).

Agreement tolerance: 0.008 of the scale span (≈ 2.2° of needle). Max measured error on accepted images: 0.0006 fraction.

---

## Perturbation design (Phase 2)

For each base image, one twin per factor per level — one thing changes, nothing else. Seven factors are pixel operations; the eighth changes parameters and re-renders.

| Factor | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| Glare | opacity 0.45, r = 0.35R | opacity 0.70, r = 0.55R | opacity 0.92, r = 0.80R |
| Motion blur | length 0.04R | length 0.08R | length 0.14R |
| Perspective tilt | 10° | 20° | 32° |
| Low light | gain 0.55, σ = 1.5 | gain 0.35, σ = 3.0 | gain 0.20, σ = 5.0 |
| Needle occlusion | hides 60–76% of shaft | hides 44–78% | hides 28–80% |
| JPEG compression | quality 60 | quality 30 | quality 10 |
| Background clutter | 8 distractors | 20 distractors | 40 distractors |
| Needle near boundary | 0.20 digit from boundary | 0.08 from boundary | 0.08 past boundary |

All seven pixel factors show monotonically increasing pixel-level change with severity (tested). Clutter and occlusion never touch the dial discs or the needle tip (enforced by a geometry guard and tested).

**Twin acceptance policy (R6.5):** a twin the verifier cannot read is kept and flagged `verifier_unreadable`. A twin it reads confidently and gets wrong is rejected to the ledger. Every drop has a reason.

---

## Harness and self-test gate (Phase 3)

Six checks must pass before any model is graded. The run exits with code 2 on any failure.

| Check | Pass condition |
|---|---|
| `dataset_size` | ≥ 50 questions |
| `image_hashes` | every image file matches its recorded SHA-256 |
| `oracle_perfect` | reads the answer key directly; must score exactly 100% |
| `anti_oracle_zero` | always-wrong model must score exactly 0% |
| `random_near_chance` | uniform-random baseline must stay within analytic chance + 4σ |
| `classical_cv_floor` | classical CV reader ≥ 95% on clean (unperturbed) images |

**Held-out run (seed 7101, 258 questions):** all six checks pass.

---

## Error taxonomy (Phase 4)

Every wrong answer is classified in this order:

| Class | Meaning |
|---|---|
| `abstained` | model returned no numeric reading |
| `unit_scale` | reading is in a different unit or scale than the dial |
| `order_of_magnitude` | reading differs from truth by a factor near a power of ten |
| `carry` | meter digit off by one, lower dial was near a digit boundary |
| `rotation_direction` | reading matches what a reversed-rotation reader would give |
| `other` | none of the above |

---

## Calibration (Phase 4)

Confidence is the value the model returns in its JSON response. Calibration measures whether that number is meaningful.

- **ECE (Expected Calibration Error):** weighted mean of |accuracy − confidence| across five bins. 0 = perfectly calibrated.
- **High-confidence wrong rate:** share of answers with confidence ≥ 0.8 that are incorrect. The dangerous failure mode.

---

## Billing task (Phase 4)

Two meter images (previous, current) plus a seeded synthetic slab tariff in rupees. The model's Q1 readings on both images are used to compute a bill; the true bill is computed from the true readings. Error = `|model_bill − true_bill|` in rupees and percent. This shows how a visual reading error compounds through the tariff slabs.

---

## Results (from held-out runs)

### Verification

| Dataset | Seed | Candidates | Accepted | Rejection reasons |
|---|---|---|---|---|
| Phase 0 gauges | 7 | 60 | 59 | 1 × `at_scale_limit` |
| Phase 1 meters | 7007 | 300 | 233 | 67 × `ambiguous_units_dial` |
| Phase 2 perturbed | 7101 | — | 166 images (7 bases × 8 factors × 3 levels) | 11 rejections documented |

### Carry-boundary proof (Phase 1)

On 71 boundary-slice images: carry-aware reader **100%**, naive floor reader **0%**. Required gap ≥ 50 points; actual gap = 100 points. Check: **PASS**.

### Baseline evaluation (Phase 3, 258 questions, seed 7101)

| Model | Accuracy | Valid JSON | Abstained |
|---|---|---|---|
| oracle | 100.0% | 100% | 0% |
| classical_cv | 69.4% | 69.4% | 30.6% |
| random | 6.6% | 100% | 0% |

### Taxonomy (Phase 4, same run)

| Model | correct | abstained | carry | unit/scale | OOM | other |
|---|---|---|---|---|---|---|
| oracle | 258 | 0 | 0 | 0 | 0 | 0 |
| classical_cv | 179 | 79 | 0 | 0 | 0 | 0 |
| random | 17 | 0 | 49 | 60 | 3 | 129 |

### Calibration (Phase 4)

| Model | ECE | High-conf (≥ 0.8) wrong |
|---|---|---|
| oracle | 0.000 | 0 / 258 (0%) |
| classical_cv | 0.000 | 0 / 179 (0%) |
| random | 0.432 | 41 / 45 (91%) |

### Billing (Phase 4, 20 meter pairs)

| Model | Mean error (₹) | Max error (₹) | Mean error (%) |
|---|---|---|---|
| oracle | ₹0.00 | ₹0.00 | 0.0% |
| classical_cv | ₹0.00 | ₹0.00 | 0.0% |
| random | ₹143,164 | ₹580,679 | 35,028% |

The random model's worst pair shows how a large visual reading error amplifies through the tariff slabs — a 35,000% billing overcharge.

### Classical CV by factor and level

The classical reader is robust to JPEG compression (100% all levels) and boundary pointers (100% all levels). It fails at level 3 for perspective tilt (0/6), low light (0/7) and motion blur (1/7).

---

## Quick start

```bash
# build the Docker image and run all tests
make build
make test

# generate datasets (each writes to datasets/)
make gen-gauges          # Phase 0: 60 gauge images
make gen-meters          # Phase 1: 300 meter images
make gen-dataset         # Phase 2: 166 perturbed images

# evaluate baselines (self-test gate runs first)
make score-phase4        # Phase 4: taxonomy + calibration + billing
make report-phase4       # write reports/phase4_report.md

# add a real API model (key from environment variable)
# Pass your API key at runtime using -e flag:
docker run --rm \
  -e OPENAI_API_KEY \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  -v "$(pwd)/cache:/app/cache" \
  dialtrust python -m dialtrust.cli evaluate \
    --dataset datasets/perturbed_v1 \
    --out reports/phase3_results \
    --models openai:gpt-4o \
    --cache cache

# replay the full report from cache (no key needed)
docker run --rm \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  -v "$(pwd)/cache:/app/cache" \
  dialtrust python -m dialtrust.cli evaluate \
    --dataset datasets/perturbed_v1 \
    --out reports/phase3_results \
    --models openai:gpt-4o \
    --cache cache \
    --replay
```

### Running the demo in Docker

The demo pipeline evaluates models on a small dataset. To run it with API models, pass the required key at runtime:

```bash
# For Gemini (default demo model)
docker run --rm \
  -e GEMINI_API_KEY=your_key_here \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  dialtrust make demo

# For OpenAI GPT-4o
docker run --rm \
  -e OPENAI_API_KEY=your_key_here \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  dialtrust make demo

# For Anthropic Claude
docker run --rm \
  -e ANTHROPIC_API_KEY=your_key_here \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  dialtrust make demo
```

The API keys are **never** baked into the Docker image. They must be provided at runtime for security.

---

## Key design decisions

**Truth by construction.** No human annotated any image. The answer key is locked before the first pixel is drawn. The renderer's parameter set is the only source of truth.

**Verifier independence as a code property.** A test scans the verifier's AST imports and fails the build if it ever touches the renderer. The verifier receives only pixels and the printed scale spec.

**Carry rule resolved form.** The naive formula `d_k = round(e_k − e_{k−1}/10)` fails when the lower pointer crosses 12 o'clock. The resolved form builds the lower position from already-decided digits. `docs/meter_spec.md` section 5 documents both and the wrap condition that separates them.

**Paired perturbation.** Every twin changes exactly one factor. The same random stream seeds all three levels so only magnitude changes, not placement. This makes failures attributable to a single cause.

**Deterministic seeds.** `numpy.random.SeedSequence` throughout. Same seed → identical SHA-256 hashes. Tested.

**Replay mode.** Every API request is cached by a hash of `(provider, model, prompt_sha256, image_sha256s, params)`. The API key is sent in a header and never stored. Judges reproduce the full report from cache without any keys.

**Seven-class taxonomy.** Errors are classified in a fixed decision order so each wrong answer gets exactly one label. This prevents ambiguous attribution and makes the dominant failure mode per model explicit.

---

## Limitations

- All images are synthetic. Real meter photos have lens distortion, dirty faces and lighting conditions the perturbation models do not capture.
- The gauge verifier finds the needle by red colour. A non-red needle would be missed.
- The meter verifier assumes the direction convention from `docs/meter_spec.md`. It does not read printed digit labels, so a non-standard meter would be misread.
- No multimodal API model has been evaluated yet. The API adapters (OpenAI, Anthropic, Gemini) are exercised against a fake transport in the test suite but have not been run against live services. Results will be recorded in `cache/` and committed when keys are available, enabling full replay.
- Phase 5 (HTML report) and Phase 6 (demo script) are now complete. The HTML report is at `reports/full_report.html`; the walkthrough script is at `demo/DEMO.md`.

---

## Test coverage

```
tests/test_gauge.py           10 tests  Phase 0: renderer determinism, verifier agreement, independence
tests/test_meter_math.py      13 tests  Phase 1: Hypothesis property tests, carry rule, determinacy
tests/test_meter_pipeline.py  12 tests  Phase 1: pipeline, determinism, question hygiene
tests/test_perturb.py         41 tests  Phase 2: operators, boundary twins, dedupe, integration
tests/test_models.py          39 tests  Phase 3: parser, cache, API adapters, baselines, self-test, CLI
tests/test_phase4.py          34 tests  Phase 4: tariff, calibration, taxonomy, heatmap, report
tests/test_phase5.py          16 tests  Phase 5: HTML report, failure examples, demo pipeline, determinism
─────────────────────────────────────────────────────────────────────────────────────────────
Total                        164 tests  all pass in Docker (python:3.11-slim, OpenCV 4.10, NumPy 1.26)
```

---

## Repo

[https://github.com/PranavSukale/DialTrust](https://github.com/PranavSukale/DialTrust)

**Hackathon:** Innodata AI Hackathon, Track 2 — Visual Problem & Model Evaluation
