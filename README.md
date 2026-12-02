# DialTrust

**Innodata AI Hackathon · Track 2 (Visual Problem & Model Evaluation)**

---

## What it is

Utilities and industrial plants rely on people reading analog gauges and dial meters from photos. A single misread becomes a wrong invoice or a missed alarm. DialTrust is a reproducible benchmark pipeline that:

1. **Generates** synthetic gauge and meter images whose answers are correct by mathematical construction — the renderer draws from a parameter set, and the answer key comes from those parameters, never from a model.
2. **Verifies** every image independently using a classical computer-vision reader that shares no code with the renderer, then rejects or accepts it into a labelled dataset.
3. **Stress-tests** each image with eight degradation factors (glare, blur, tilt, low light, occlusion, compression, clutter, needle-near-boundary) at three severity levels.
4. **Evaluates** multimodal language models on the dataset through a self-testing harness, scores their answers, and reports exactly where they succeed and where they fail.

---

## The core problem in one picture

```
Real world:            Photo → human → reading → bill / alarm
DialTrust:             Params → renderer → image
                                              ↓
                       Verifier (independent) ← pixels only
                                              ↓
                       Model under test       ← pixels + prompt
                                              ↓
                       Scorer ← model answer vs ground truth (params)
```

The key scientific property: the ground truth is locked in before any model sees an image, and the verifier is enforced never to import the renderer (a test scans AST imports and fails the build if the rule is broken).

---

## Project structure

```
dialtrust/
├── renderer/          # Family A (gauge) and Family B (meter) image generators
│   ├── gauge.py       # linear, log and dual-scale gauges via OpenCV primitives
│   ├── meter.py       # 4–5 dial cumulative meters with alternating rotation
│   └── params.py      # sampler: GaugeParams, MeterParams, deterministic seeding
│
├── verifier/          # Independent classical CV readers (share no code with renderer)
│   ├── gauge_reader.py   # Hough + colour mask + polar tick scan → needle angle → value
│   ├── meter_reader.py   # Hough circles + face mask + carry-rule decoder
│   └── scale.py          # Fraction ↔ value mapping, agreement tolerance
│
├── perturb/           # Phase 2: single-factor twins
│   ├── ops.py         # 7 pixel factors × 3 levels (glare, blur, tilt, …)
│   ├── boundary.py    # 8th factor: needle near a scale/carry boundary
│   └── dedupe.py      # SHA-256 exact + dHash perceptual deduplication
│
├── models/            # Phase 3: adapter interface and all models
│   ├── base.py        # ModelAdapter ABC, Request, RawResponse, tolerant JSON parser
│   ├── baselines.py   # oracle, anti-oracle, random, classical CV
│   ├── api.py         # OpenAI / Anthropic / Gemini (key from env var, cached, replay-able)
│   └── cache.py       # hash-keyed request/response cache; never stores keys
│
├── questions/         # Prompt builders (Q1 reading, Q2 single digit, Q3 billing stub)
├── scoring/           # Correctness rules, Wilson CI, chance probability
├── report/            # Phase 1–3 Markdown report generators
│
├── pipeline.py        # Family A: generate → verify → manifest
├── meter_pipeline.py  # Family B: generate → verify → manifest
├── dataset_pipeline.py # Phase 2: gated bases → twins → dedupe → files
├── harness.py         # Load items, run adapter, score, summarise
├── selftest.py        # 6-check gate: oracle 100%, anti-oracle 0%, random ≤ chance+4σ, …
├── evaluate.py        # Orchestrator: gate → pre-flight → run → cache results
└── cli.py             # `python -m dialtrust.cli <command>`

datasets/
├── phase0/            # 59 gauge images (Phase 0 holdout, seed 7)
├── meters_v1/         # 233 meter images (Phase 1 holdout, seed 7007)
└── perturbed_v1/      # 166 images = 7 bases × 8 factors × 3 levels (Phase 2, seed 7101)

reports/
├── phase1_report.md   # Meter verifier agreement + carry-sensitivity proof
├── phase2_report.md   # Perturbation design, verifier outcomes, dedupe stats
├── phase3_report.md   # Self-test results, baseline accuracy table
└── phase3_results/    # selftest.json, summary.json, results.jsonl

tests/                 # 115 pytest tests; all pass in Docker
docs/meter_spec.md     # Written contract for the meter math (carry rule, angle convention, …)
Dockerfile             # python:3.11-slim + pinned deps
Makefile               # build, test, gen-gauges, gen-meters, gen-dataset, evaluate, demo
requirements.txt       # opencv-python-headless, numpy, matplotlib, pytest, hypothesis
```

---

## Image families

### Family A — single analog gauge

Three scale types, all rendered from the same codebase:

| Type | What varies | Example unit |
|---|---|---|
| **Linear** | Range, major/minor division counts, face colour, tick density | bar, psi, °C, V, kPa |
| **Logarithmic** | Decades (2–3), mantissa labels at 2–9× each decade | ppm, lux, kΩ, mbar |
| **Dual-scale** | Same needle, outer scale in one unit, inner ring in a converted unit | kPa / psi, °C / °F, bar / psi |

The needle is always red. The verifier finds it by colour. This assumption is stated as a limitation.

### Family B — multi-dial cumulative meter

4 or 5 dials. The rightmost dial rotates clockwise; each dial to its left alternates direction. The maths:

```
position  p_k = (V / 10^k) mod 10
angle     θ_k = ±36° × p_k        (+ clockwise, – counter-clockwise)
true digit d_k = floor(V / 10^k) mod 10
```

Gear-lag offsets `δ_k` shift each pointer independently of the true digit. The **carry rule** recovers the true digit despite the offset. The naive floor reader `d_k = floor(e_k)` is 0% accurate on the carry-boundary slice by design.

---

## The verification chain

```
Params ──► renderer ──► PNG bytes ──► verifier (pixels only) ──► agreement?
  │                                                                    │
  ▼                                                                 yes / no
answer key (locked)                                               manifest / rejection ledger
```

**Independence enforcement:**
- The verifier module never imports `dialtrust.renderer`. A pytest test (`test_verifier_independence`) scans its AST imports and fails the build if that rule is broken.
- The verifier receives only the image and the printed scale specification (what an operator knows from the dial label). It never receives the value.

**Agreement tolerance:** 0.008 fraction-of-scale (≈ 2.2° of needle). On accepted images the max measured error is 0.0006 fraction (Phase 0, 59 images).

---

## Perturbation design (Phase 2)

For each base image, one twin is generated per factor per level (one thing changes, nothing else). Seven factors are pixel operations on the finished image; the eighth (`needle_near_boundary`) shifts a pointer toward a decision boundary at the parameter level.

| Factor | Level 1 | Level 2 | Level 3 |
|---|---|---|---|
| Glare | opacity 0.45, r = 0.35R | opacity 0.70, r = 0.55R | opacity 0.92, r = 0.80R |
| Motion blur | length 0.04R | length 0.08R | length 0.14R |
| Perspective tilt | 10° | 20° | 32° |
| Low light | gain 0.55 | gain 0.35 | gain 0.20 |
| Needle occlusion | hides 60–76% of shaft | hides 44–78% | hides 28–80% |
| JPEG compression | quality 60 | quality 30 | quality 10 |
| Background clutter | 8 distractors | 20 distractors | 40 distractors |
| Needle near boundary | 0.20 digit from boundary | 0.08 from boundary | 0.08 past boundary |

All seven pixel factors show monotonically increasing pixel-level change with severity (tested). Clutter and occlusion never touch the dial discs or the needle tip (tested and enforced by a geometry guard).

**R6.5 twin policy:** a twin the verifier cannot read is kept and flagged `verifier_unreadable`. A twin it reads confidently and gets wrong is rejected to the rejection ledger. Every drop is recorded with a reason.

---

## Harness and self-test gate

Before any real model is graded, the harness runs six checks. The run exits with code 2 if any check fails and no model answer is recorded or cached.

| Check | Pass condition |
|---|---|
| `dataset_size` | ≥ 50 questions |
| `image_hashes` | every file matches its recorded SHA-256 |
| `oracle_perfect` | oracle (reads the answer key directly) scores exactly 100% |
| `anti_oracle_zero` | a model that is always wrong scores exactly 0% |
| `random_near_chance` | uniform-random baseline stays within chance + 4σ |
| `classical_cv_floor` | classical CV reader ≥ 95% on clean (unperturbed) images |

**Held-out run (seed 7101, Phase 3):** all six checks pass. Oracle 100%, random 6.6%, classical CV 69.4% (258 questions).

---

## Model interface

```python
class ModelAdapter(ABC):
    model_id: str
    kind: str          # "baseline" | "api"

    def predict(self, req: Request) -> RawResponse: ...
```

Every model — baseline, API, or hypothetical — implements this one method. Baselines get the private answer key in `req.context`; API models never do (enforced in a test). The request cache keys on a hash of `(provider, model, prompt_sha256, image_sha256s, params)`. The API key is sent in a header and is never stored anywhere.

**Replay mode** (`--replay`): the full report can be regenerated from recorded responses with no API keys and no network access.

---

## Results to date (from held-out runs)

| Dataset | Seed | Accepted | Agreement |
|---|---|---|---|
| Phase 0 gauges | 7 | 59/60 | 100% (1 rejected: `at_scale_limit`) |
| Phase 1 meters | 7007 | 233/300 | 100% carry-aware; naive 0% on boundary slice |
| Phase 2 perturbed | 7101 | 166 images | Classical CV: 100% JPEG, 0% tilt/low-light L3 |
| Phase 3 baseline eval | 7101 | 258 questions | Oracle 100%, random 6.6%, CV 69.4% |

**Carry-boundary proof (Phase 1):** carry-aware reader 100%, naive reader 0% on 71 boundary-slice images. Gap is 100 percentage points against a required 50. Check: **PASS**.

---

## Quick start

```bash
# build and test
make build
make test

# generate a Phase 0 gauge dataset (60 images)
make gen-gauges

# generate a Phase 1 meter dataset (300 images, held-out seed)
make gen-meters

# generate the Phase 2 perturbed dataset (7 bases × 8 factors × 3 levels)
make gen-dataset

# run the self-test gate + baseline evaluation
docker run --rm \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  dialtrust python -m dialtrust.cli evaluate \
    --dataset datasets/perturbed_v1 \
    --out reports/phase3_results

# evaluate with an API model (key from env var, results cached)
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

# replay the full report from recorded responses (no key needed)
python -m dialtrust.cli evaluate \
  --dataset datasets/perturbed_v1 \
  --out reports/phase3_results \
  --models openai:gpt-4o \
  --cache cache \
  --replay
```

---

## Key design decisions

**Truth by construction, not by annotation.** The renderer's parameter set is the ground truth. No human annotated any image. The answer key is locked before the first pixel is drawn.

**Verifier independence as a code property.** It is not enough to say the verifier is independent. A test scans its imports and fails the CI run if it ever touches the renderer. The verifier receives only pixels and the printed scale spec.

**Carry rule resolved form.** The naïve carry formula `d_k = round(e_k − e_{k−1}/10)` is wrong when the lower pointer crosses 12 o'clock (a wrap that occurs in 28% of boundary-slice cases in our data). The verifier uses a resolved form that builds the lower position from already-decided digits. `docs/meter_spec.md` section 5 documents both forms and the reason for the difference.

**Paired perturbation design.** Every twin changes exactly one factor. This makes failures attributable to a cause. The same random stream seeds all three levels of a factor, so only the magnitude changes between levels, not the placement or orientation.

**Deterministic seeds everywhere.** `numpy.random.SeedSequence` is used throughout. Generating the same seed twice gives identical SHA-256 hashes. This is tested.

**Replay mode.** Every API call is cached by a hash of the model, prompt, image bytes and sampling parameters. Judges can reproduce the full report from recorded responses without any API keys.

---

## Limitations (stated)

- All images are synthetic. Real meter photos have lens distortion, dirty faces and varying lighting not captured by the perturbation models.
- The gauge verifier finds the needle by red colour. A meter or gauge with a non-red needle would be misread.
- The meter verifier assumes the direction convention (rightmost dial clockwise, alternating). It does not read the printed digit labels.
- Phase 4 (error taxonomy, calibration, billing task) and Phase 5 (full HTML report with failure examples) are not yet complete.
- No multimodal API model has been evaluated at the time of writing. The API adapters are exercised against a fake transport in the test suite but have not been run against live services. Results will be recorded in the cache and committed when keys become available.

---

## Test coverage

```
tests/test_gauge.py          10 tests  Phase 0: renderer determinism, verifier agreement, independence
tests/test_meter_math.py     13 tests  Phase 1: property tests (Hypothesis), carry rule, determinacy
tests/test_meter_pipeline.py 12 tests  Phase 1: pipeline, determinism, question hygiene
tests/test_perturb.py        41 tests  Phase 2: operators, boundary twins, dedupe, integration
tests/test_models.py         39 tests  Phase 3: parser, cache, API adapters, baselines, self-test, CLI
─────────────────────────────────────
Total                       115 tests  all pass in Docker (python:3.11-slim, OpenCV 4.10, NumPy 1.26)
```

---

## Repo

[https://github.com/PranavSukale/DialTrust](https://github.com/PranavSukale/DialTrust)

**Hackathon:** Innodata AI Hackathon, Track 2 — Visual Problem & Model Evaluation
