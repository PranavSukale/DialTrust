IMAGE ?= dialtrust
RUN = docker run --rm -v "$(CURDIR)/datasets:/app/datasets" -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

.PHONY: build test gen-gauges gen-meters verify-meters report-phase1 gen-dataset report-phase2 score-phase4 report-phase4 demo

build:
	docker build -t $(IMAGE) .

test: build
	docker run --rm $(IMAGE) python -m pytest -q

gen-gauges: build
	$(RUN) python -m dialtrust.cli gen-gauges --n 60 --seed 7 --out datasets/phase0

# Phase 1: held-out meter dataset (seed 7007 is in the held-out range 7000-7999), verify from disk, report.
gen-meters: build
	$(RUN) python -m dialtrust.cli gen-meters --n 300 --boundary-share 0.3 --seed 7007 --out datasets/meters_v1

verify-meters:
	$(RUN) python -m dialtrust.cli verify --dataset datasets/meters_v1

report-phase1:
	$(RUN) python -m dialtrust.cli report-phase1 --dataset datasets/meters_v1 --out reports/phase1_report.md

# Phase 2: paired perturbation dataset (seed 7101 is in the held-out range).
gen-dataset: build
	$(RUN) python -m dialtrust.cli gen-dataset --n-gauges 3 --n-meters 4 --seed 7101 --out datasets/perturbed_v1

report-phase2:
	$(RUN) python -m dialtrust.cli report-phase2 --dataset datasets/perturbed_v1 --out reports/phase2_report.md

# Phase 4: scoring, taxonomy, calibration, billing.
score-phase4:
	$(RUN) python -m dialtrust.cli score-phase4 --results reports/phase3_results --dataset datasets/perturbed_v1 --out reports/phase4_results

report-phase4:
	$(RUN) python -m dialtrust.cli report-phase4 --phase4-dir reports/phase4_results --dataset datasets/perturbed_v1 --out reports/phase4_report.md

# Extended in later phases to run generate -> verify -> evaluate -> report.
demo: gen-gauges
