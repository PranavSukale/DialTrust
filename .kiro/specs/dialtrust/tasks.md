# DialTrust: Tasks

Each phase ends with a run and a check before the next one starts.

## Phase 0: skeleton, Docker, Family A, verifier agreement
- [x] 0.1 Repo skeleton, `requirements.txt`, `Dockerfile`, `Makefile`, `.gitignore`, `.dockerignore`
- [x] 0.2 Gauge params, sampler, renderer (linear, log, dual)
- [x] 0.3 Independent gauge verifier (no renderer import)
- [x] 0.4 CLI `gen-gauges`: generate, verify, write manifest and rejection ledger
- [x] 0.5 Tests: renderer determinism, truth mapping, verifier agreement, verifier independence
- [x] 0.6 Run tests locally and in Docker. Inspect images. Record agreement rate.

## Phase 1: Family B meter
- [x] 1.1 Meter params and renderer with alternating directions and consistent angles
- [x] 1.2 Meter verifier with carry rule
- [x] 1.3 Carry-boundary slice
- [x] 1.4 Tests and run

## Phase 2: perturbation, manifest, dedupe
- [x] 2.1 Eight perturbation factors x 3 levels
- [x] 2.2 Manifest JSONL with hashes, factor, level
- [x] 2.3 Dedupe (sha256 + dHash)
- [x] 2.4 Tests and run

## Phase 3: models and self-test
- [ ] 3.1 Adapter interface, oracle, random, classical CV
- [ ] 3.2 API adapters (OpenAI, Anthropic, Gemini) with env keys and request cache
- [ ] 3.3 Questions Q1, Q2, Q3 and prompt builder
- [ ] 3.4 Self-test gate with negative test
- [ ] 3.5 Tests and run

## Phase 4: scoring
- [x] 4.1 Correctness, taxonomy
- [x] 4.2 Heatmaps data, Wilson CI, small-n flag
- [x] 4.3 Calibration
- [x] 4.4 Billing task and error in rupees
- [x] 4.5 Tests and run

## Phase 5: report and replay
- [ ] 5.1 Markdown and HTML generator with charts
- [ ] 5.2 Failure example selection
- [ ] 5.3 `--replay` mode
- [ ] 5.4 `make demo` end to end in Docker

## Phase 6: docs
- [ ] 6.1 `README.md`
- [ ] 6.2 `docs/TECHNICAL.md`
- [ ] 6.3 `demo/DEMO.md` with a real rejected image
