IMAGE ?= dialtrust
RUN = docker run --rm -v "$(CURDIR)/datasets:/app/datasets" -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

.PHONY: build test gen-gauges gen-meters verify-meters report-phase1 demo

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

# Extended in later phases to run generate -> verify -> evaluate -> report.
demo: gen-gauges
