# DialTrust Phase 3 report: model harness, baselines and self-test

Every number is read from `selftest.json` and `summary.json` written by `dialtrust.cli evaluate`.

## Run `phase3_results`: dataset `datasets/perturbed_v1`, 258 questions

### Harness self-test (runs before any model is graded)

| check | result | detail |
|---|---|---|
| dataset_size | PASS | 258 questions (need >= 50) |
| image_hashes | PASS | all image hashes match |
| oracle_perfect | PASS | oracle accuracy 1.0000, valid JSON 1.0000 (need 1.0 and 1.0) |
| anti_oracle_zero | PASS | always-wrong model accuracy 0.0000 (need 0.0) |
| random_near_chance | PASS | random accuracy 0.0659; analytic chance 0.0471; limit 0.1027 (chance + 4 sd + 1/n) |
| classical_cv_floor | PASS | classical CV accuracy 1.0000 on 11 clean questions (need >= 0.95, n >= 5) |

Gate result: **PASS**.

### Model accuracy (95% Wilson interval)

| model | kind | all questions | gauge Q1 | meter Q1 | meter Q2 | valid JSON | abstained |
|---|---|---|---|---|---|---|---|
| classical_cv | baseline | 179/258 = 69.4% [63.5-74.7] | 43/74 = 58.1% [46.7-68.7] | 68/92 = 73.9% [64.1-81.8] | 68/92 = 73.9% [64.1-81.8] | 69.4% | 30.6% |
| oracle | baseline | 258/258 = 100.0% [98.5-100.0] | 74/74 = 100.0% [95.1-100.0] | 92/92 = 100.0% [96.0-100.0] | 92/92 = 100.0% [96.0-100.0] | 100.0% | 0.0% |
| random | baseline | 17/258 = 6.6% [4.2-10.3] | 3/74 = 4.1% [1.4-11.3] | 0/92 = 0.0% [0.0-4.0] | 14/92 = 15.2% [9.3-23.9] | 100.0% | 0.0% |

### Classical CV baseline by factor and level (correct / n)

| factor | level 0 (base) | level 1 | level 2 | level 3 |
|---|---|---|---|---|
| background_clutter | - | 10/11 | 11/11 | 10/11 |
| glare | - | 7/9 | 8/11 | 6/11 |
| jpeg_compression | - | 11/11 | 11/11 | 11/11 |
| low_light | - | 11/11 | 4/11 | 0/11 |
| motion_blur | - | 11/11 | 7/10 | 2/11 |
| needle_near_boundary | - | 7/7 | 7/7 | 7/7 |
| needle_occlusion | - | 8/11 | 8/11 | 7/11 |
| none | 11/11 | - | - | - |
| perspective_tilt | - | 4/11 | 0/11 | 0/9 |

## Models declared

| model id | kind | how its results were produced |
|---|---|---|
| classical_cv | baseline | computed locally, no key, no network |
| oracle | baseline | computed locally, no key, no network |
| random | baseline | computed locally, no key, no network |

See `docs/MODELS.md` for what each baseline is and is not allowed to see.

## Limitations

- No multimodal API model has been run. No provider key was available, so the API adapters are verified against a fake transport only. They have not been exercised against the live services.
- `classical_cv` is told the printed scale spec and units, because it cannot read text. API models get only the image and the prompt.
- `random` draws uniformly from the answer space (scale range, dial count). Its chance rate is analytic, so the self-test is a check on the harness, not on any model.
- Scoring here is the minimal correctness rule. The error taxonomy, calibration and billing come in Phase 4.
