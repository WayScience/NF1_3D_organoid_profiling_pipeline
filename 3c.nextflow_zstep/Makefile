SHELL := /usr/bin/env bash
export PYENV_VERSION ?= system

RUN_ID ?=
MANIFEST ?= manifest/smoke_test_image_set.yaml
MANIFEST_OUTPUT ?= manifest/generated_manifest.yaml
IMAGE_SETS ?=
IMAGE_SETS_INDEX ?= manifest/image_sets_index.csv
INDEX_OUTPUT ?= manifest/image_sets_index.csv
SOURCE_ROOT ?= /pl/active/koala/nf1-3d-zstep-workflow-db
RESULTS_ROOT ?= /pl/active/koala/nf1-3d-zstep-workflow-db/results
PATIENT ?=
WELL_FOV ?=
MASK_GROUP ?=
PROFILE ?= local
ACCOUNT ?=
PARTITION ?= acpu
QOS ?= cpu-normal
SUBMIT_HOST ?=
UV_PROJECT_ENVIRONMENT ?=
FEATURE_CPUS ?= 2
FEATURE_MEMORY ?= 32 GB
FEATURE_TIME ?= 2h
COORDINATOR_TIME ?= 1-00:00:00

MANIFEST_ARGS :=
ifneq ($(strip $(SOURCE_ROOT)),)
MANIFEST_ARGS += --source-root "$(SOURCE_ROOT)"
endif
ifneq ($(strip $(PATIENT)),)
MANIFEST_ARGS += --patient "$(PATIENT)"
endif
ifneq ($(strip $(WELL_FOV)),)
MANIFEST_ARGS += --well-fov "$(WELL_FOV)"
endif
ifneq ($(strip $(MASK_GROUP)),)
MANIFEST_ARGS += --mask-group "$(MASK_GROUP)"
endif

# PATIENT / WELL_FOV / MASK_GROUP narrow the image-sets index the run reads,
# so `make run PATIENT=... WELL_FOV=... MASK_GROUP=...` runs exactly the
# matching rows (any subset of the three may be given). Filtering only
# applies when an index is the selected source; with IMAGE_SETS_INDEX empty
# (manifest / --image-sets mode) the selectors are left alone and no index is
# read. IMAGE_SETS_INDEX stays the user's input: a command-line value cannot
# be reassigned from inside the Makefile, so the index actually passed to the
# run is EFFECTIVE_INDEX. The filtered file is shared scratch; bin/
# nf1-nextflow-zstep copies it into each run's own directory at submit time.
FILTERED_INDEX := manifest/filtered_image_sets_index.csv
INDEX_SOURCE := $(IMAGE_SETS_INDEX)
EFFECTIVE_INDEX := $(IMAGE_SETS_INDEX)
ifneq ($(strip $(IMAGE_SETS_INDEX)),)
ifneq ($(strip $(PATIENT)$(WELL_FOV)$(MASK_GROUP)),)
EFFECTIVE_INDEX := $(FILTERED_INDEX)
FILTER_DEP := filter-index
endif
endif

RUN_ARGS :=
ifneq ($(strip $(RUN_ID)),)
RUN_ARGS += --run-id "$(RUN_ID)"
endif
ifneq ($(strip $(UV_PROJECT_ENVIRONMENT)),)
RUN_ARGS += --uv-project-environment "$(UV_PROJECT_ENVIRONMENT)"
endif
ifneq ($(strip $(EFFECTIVE_INDEX)),)
RUN_ARGS += --image-sets-index "$(EFFECTIVE_INDEX)" --source-root "$(SOURCE_ROOT)"
else ifneq ($(strip $(IMAGE_SETS)),)
RUN_ARGS += --image-sets "$(IMAGE_SETS)"
else
RUN_ARGS += --manifest "$(MANIFEST)"
endif
RUN_ARGS += --results-root "$(RESULTS_ROOT)"
# NOTE: FEATURIZE_IMAGE_SET memory/cpus/time are sized per image set from
# its z-step by plan_image_sets.py's Z_STEP_RESOURCES table -- the .nf
# workflow reads each task's request from the plan line. These FEATURE_*
# variables remain as fallbacks (e.g. --manifest runs without a plan) and
# size the coordinator's own defaults.
RUN_ARGS += --feature-cpus "$(FEATURE_CPUS)"
RUN_ARGS += --feature-memory "$(FEATURE_MEMORY)"
RUN_ARGS += --feature-time "$(FEATURE_TIME)"

.PHONY: filter-index help check doctor preflight clear-output clear-output-dry-run build-manifest validate-manifest build-image-sets-index run submit submit-dry-run smoke clean

filter-index:
	@awk -F, -v p="$(PATIENT)" -v w="$(WELL_FOV)" -v m="$(MASK_GROUP)" \
	  'NR==1 || ((p==""||$$1==p) && (w==""||$$2==w) && (m==""||$$3==m))' "$(INDEX_SOURCE)" > "$(FILTERED_INDEX)"
	@n=$$(($$(wc -l < "$(FILTERED_INDEX)") - 1)); echo "filter-index: $$n image set(s) selected -> $(FILTERED_INDEX)"; \
	  [ "$$n" -gt 0 ] || { echo "no index rows match PATIENT/WELL_FOV/MASK_GROUP" >&2; exit 1; }

help:
	@bash bin/nf1-nextflow-zstep --help

check:
	@bash bin/nf1-nextflow-zstep check

doctor:
	@bash bin/nf1-nextflow-zstep doctor

preflight:
	@bash bin/nf1-nextflow-zstep preflight $(if $(RUN_ID),--run-id "$(RUN_ID)") --results-root "$(RESULTS_ROOT)" --account "$(ACCOUNT)" --partition "$(PARTITION)" --qos "$(QOS)"

clear-output:
	@bash bin/nf1-nextflow-zstep clear-output $(if $(RUN_ID),--run-id "$(RUN_ID)") --results-root "$(RESULTS_ROOT)"

clear-output-dry-run:
	@bash bin/nf1-nextflow-zstep clear-output $(if $(RUN_ID),--run-id "$(RUN_ID)") --results-root "$(RESULTS_ROOT)" --dry-run

build-manifest:
	@python3 scripts/build_manifest.py $(MANIFEST_ARGS) --output "$(MANIFEST_OUTPUT)"

validate-manifest:
	@python3 scripts/build_manifest.py --validate-only --output "$(MANIFEST)"

build-image-sets-index:
	@python3 scripts/build_image_sets_index.py --source-root "$(SOURCE_ROOT)" --output "$(INDEX_OUTPUT)"

run: $(FILTER_DEP)
	@NF1_ZSTEP_ACCOUNT="$(ACCOUNT)" NF1_ZSTEP_PARTITION="$(PARTITION)" NF1_ZSTEP_QOS="$(QOS)" \
	  bash bin/nf1-nextflow-zstep run --profile "$(PROFILE)" $(RUN_ARGS) --account "$(ACCOUNT)" --partition "$(PARTITION)" --qos "$(QOS)"

submit: $(FILTER_DEP)
	@bash bin/nf1-nextflow-zstep submit $(RUN_ARGS) --coordinator-time "$(COORDINATOR_TIME)" --account "$(ACCOUNT)" --partition "$(PARTITION)" --qos "$(QOS)" $(if $(SUBMIT_HOST),--submit-host "$(SUBMIT_HOST)")

submit-dry-run: $(FILTER_DEP)
	@bash bin/nf1-nextflow-zstep submit $(RUN_ARGS) --coordinator-time "$(COORDINATOR_TIME)" --account "$(ACCOUNT)" --partition "$(PARTITION)" --qos "$(QOS)" $(if $(SUBMIT_HOST),--submit-host "$(SUBMIT_HOST)") --dry-run

smoke:
	@bash bin/nf1-nextflow-zstep smoke $(if $(RUN_ID),--run-id "$(RUN_ID)")

clean:
	@printf 'Generated z-step artifacts default to $(RESULTS_ROOT).\n'
