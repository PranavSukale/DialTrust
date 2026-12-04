# DialTrust — 3-Minute Walkthrough Script

**Format:** screen recording or live demo. Estimated time: 3 minutes.
**Audience:** hackathon judges who want to see the pipeline run, not just read about it.

---

## Minute 1: what the problem is and what DialTrust generates (0:00–1:00)

**[Show the terminal]**

> "Utilities read analog gauges and meters from photos. A wrong reading becomes a wrong bill or a missed alarm. The challenge is evaluating whether an AI model can do this reliably. DialTrust generates synthetic images whose answers are mathematically correct by construction, then evaluates models on them."

```bash
# Generate 2 gauges and 2 meter bases, with all 8 perturbation factors at 3 levels each.
# This runs entirely in Docker — no API key needed for generation.
docker run --rm \
  -v "$(pwd)/datasets:/app/datasets" \
  dialtrust python -m dialtrust.cli gen-dataset \
    --n-gauges 2 --n-meters 2 --seed 7101 --out datasets/demo
```

**[Pause while it runs — takes ~30 seconds]**

**[Open `datasets/demo/summary.json`]**

> "88 images total — 4 base images plus 24 twins per base (8 factors × 3 levels). Every twin changes exactly one thing."

**[Show one base gauge and its motion-blur twins side by side from `datasets/demo/images/`]**

> "Notice the answer key is in `answer_key.jsonl`, separate from `questions.jsonl`. The model never sees the answer key."

**[Show one line from each file]**

> "Now watch what happens when the independent verifier rejects an image."

**[Show `rejection_ledger.jsonl` — find a row with reason `at_scale_limit` or `ambiguous_units_dial`]**

> "This image was rejected because the needle was resting on the scale limit — the verifier can't tell which side of the stop it's on. It goes to the ledger with the reason. Nothing is silently dropped."

---

## Minute 2: the self-test gate and baseline evaluation (1:00–2:00)

**[Terminal]**

```bash
# Run the self-test gate + three baselines (oracle, random, classical CV).
# No API key needed for baselines.
docker run --rm \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  dialtrust python -m dialtrust.cli evaluate \
    --dataset datasets/demo \
    --out reports/demo_results \
    --min-clean 3

# To evaluate with an API model (e.g., Gemini), pass the key at runtime:
# docker run --rm \
#   -e GEMINI_API_KEY=your_key_here \
#   -v "$(pwd)/datasets:/app/datasets" \
#   -v "$(pwd)/reports:/app/reports" \
#   dialtrust python -m dialtrust.cli evaluate \
#     --dataset datasets/demo \
#     --out reports/demo_results \
#     --models gemini:gemini-2.0-flash-exp \
#     --min-clean 3
```

**[Show output as it prints — 3 lines like `oracle n=135 accuracy=1.000`]**

> "Before grading any model, the harness runs six checks. If the oracle doesn't score 100%, there's a bug in the pipeline — not in the model."

**[Open `reports/demo_results/selftest.json`]**

> "All six pass. The oracle gets 100%, the always-wrong anti-oracle gets 0%, the random baseline stays within analytic chance + 4 standard deviations, and the classical CV reader hits 100% on the 11 clean base images."

> "Now score Phase 4 — taxonomy, calibration, billing."

```bash
docker run --rm \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  dialtrust python -m dialtrust.cli score-phase4 \
    --results reports/demo_results \
    --dataset datasets/demo \
    --out reports/demo_phase4
```

---

## Minute 3: the full HTML report with failure examples (2:00–3:00)

**[Terminal]**

```bash
docker run --rm \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  dialtrust python -m dialtrust.cli report-full \
    --phase4-dir reports/demo_phase4 \
    --dataset datasets/demo \
    --out-md reports/demo_report.md \
    --out-html reports/demo_report.html
```

**[Open `reports/demo_report.html` in a browser]**

> "One self-contained HTML file — no external resources, no JavaScript. Everything is embedded."

**[Scroll to the accuracy heatmap]**

> "This is where the classical CV reader breaks down. It handles JPEG compression fine — 100% at every level. But at tilt level 3, 0%. At low-light level 3, 0%. The heatmap shows exactly which conditions matter."

**[Scroll to Failure Examples]**

> "Five failure cases with the actual image, the model answer and the ground truth. This one is taxonomy class `abstained` — the reader couldn't locate the needle under strong blur and returned null. That's not a wrong answer; it's a refusal. We track that separately."

**[Scroll to Billing Impact]**

> "The oracle's billing error is ₹0.00. The random baseline's mean billing error is ₹143,000 on a tariff where the typical bill is a few hundred rupees. This is what a visual reading error costs downstream — not in accuracy percentage points, but in money."

> "To add a real model like GPT-4o or Gemini, pass your API key at runtime using `-e OPENAI_API_KEY=your_key` or `-e GEMINI_API_KEY=your_key` when running the Docker container. The responses are cached. Anyone can then replay the full report without a key. The cache is in `cache/` — commit it with the code."

**[End]**

---

## Running the full demo pipeline

The quickest way to run the complete demo (generation → evaluation → scoring → report) is:

```bash
# Without API models (baselines only)
docker run --rm \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  dialtrust make demo

# With Gemini API model (requires key at runtime)
docker run --rm \
  -e GEMINI_API_KEY=your_key_here \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  dialtrust make demo

# With OpenAI GPT-4o (requires key at runtime)
docker run --rm \
  -e OPENAI_API_KEY=your_key_here \
  -v "$(pwd)/datasets:/app/datasets" \
  -v "$(pwd)/reports:/app/reports" \
  dialtrust make demo
```

This runs the entire pipeline end-to-end in under 2 minutes.

---

## Notes for the presenter

- The demo dataset uses seed 7101, the same as the held-out evaluation, so the numbers in the report match what is in `reports/phase3_results/` and `reports/phase4_results/`.
- If Docker is slow, pre-build the image: `docker build -t dialtrust .`
- The rejected image shown in Minute 1 should be `A-0007-0029.png` from `datasets/phase0/rejected/` — that is the one rejected with `at_scale_limit` in the Phase 0 run. Use it if the demo dataset doesn't produce a visually obvious rejection.
- All commands print their output to stdout. The pipeline exits with code 2 if the self-test gate fails, so the terminal shows a clear failure message if something is wrong.
- The full pipeline on this demo dataset takes under 2 minutes on a modern laptop inside Docker.
