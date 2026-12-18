# Voicekit: build, test, run and release tasks.  `make help` lists the targets.

SHELL := /usr/bin/env bash -euo pipefail

CARGO := cargo
CARGO_FLAGS :=
RELEASE_FLAGS := --release
WORKSPACE := --workspace
CORE_TEST := $(CARGO) test -p voicekit-core
INTEGRATION_FEATURE := --features integration

FIXTURE_DIR := crates/voicekit-core/fixtures
HELLO_WAV := $(FIXTURE_DIR)/hello.wav
SAMPLE_RATE := 16000
DURATION_SECS := 2

# Local model paths (override for non-standard layouts).
MODELS_DIR ?= $(PWD)/models
REGISTRY ?= $(PWD)/models.toml
LOCAL_CONFIG ?= $(PWD)/config.local.toml

# ORT is loaded at runtime via dlopen (load-dynamic feature).
ORT_DYLIB_PATH ?= /usr/local/lib/python3.13/dist-packages/onnxruntime/capi/libonnxruntime.so.1.29.0
export ORT_DYLIB_PATH
-include .env
export

# Build llama.cpp and the Rust code for this machine's CPU (about twice as fast
# on the LLM). Do not use for Docker or release builds that run on other CPUs.
export RUSTFLAGS ?= -C target-cpu=native

.PHONY: build build-dev build-server fmt fmt-check lint test test-integration \
        test-e2e test-all test-scripts check-models fixtures models models-clean run run-dev \
        probe-stt probe-llm probe-tts probe-loop probe-bench-threads \
        clean clean-fixtures clean-orphans docker-build docker-push docker-release \
        ci help py-install py-test py-lint py-fmt py-fmt-check

# Build

build:
	$(CARGO) build $(WORKSPACE) $(RELEASE_FLAGS)

build-dev:
	$(CARGO) build $(WORKSPACE)

build-server:
	$(CARGO) build -p voicekit-server $(RELEASE_FLAGS)

# Format and lint

fmt:
	$(CARGO) fmt --all

fmt-check:
	$(CARGO) fmt --all -- --check

lint:
	$(CARGO) clippy $(WORKSPACE) --all-targets -- -D warnings

# Unit tests: no model files needed, safe in CI.
# `make test` runs all of them in one cargo run. `make test-NAME` runs one,
# where NAME is the part before the colon.

UNIT_TESTS := \
              session:session_test \
              session-flow:session_flow_test \
              vad:vad_test \
              sentence:sentence_test \
              text-clean:text_clean_test \
              config:config_test \
              llm-format:llm_format_test \
              llm-threads:llm_threads_test \
              llm-prefix:llm_prefix_test \
              stt-tokenizer:stt_tokenizer_test \
			  stt-logic:stt_logic_test \
              tts-ids:tts_test \
			  tts-split:tts_split_test

test_name = $(word 1,$(subst :, ,$(1)))
test_bin = $(word 2,$(subst :, ,$(1)))

test:
	$(CORE_TEST) $(foreach t,$(UNIT_TESTS),--test $(call test_bin,$(t))) $(CARGO_FLAGS)
	$(CARGO) test -p voicekit-server $(CARGO_FLAGS)

define unit_rule
.PHONY: test-$(1)
test-$(1):
	$$(CORE_TEST) --test $(2) $$(CARGO_FLAGS)
endef
$(foreach t,$(UNIT_TESTS),$(eval $(call unit_rule,$(call test_name,$(t)),$(call test_bin,$(t)))))

# Integration tests: need the model files (run `make models` first).
# One at a time (`make test-llm`) or all in one cargo run (`make test-integration`).
# Single test thread: llama.cpp can only be initialised once at a time.

INTEGRATION_TESTS := \
                     vad-integration:vad_integration_test \
                     stt:stt_test \
                     llm:llm_test \
                     tts:tts_integration_test \
                     session-integration:session_integration_test

INTEGRATION_ENV := VOICEKIT_INTEGRATION=1 VOICEKIT_REGISTRY=$(REGISTRY) VOICEKIT_MODELS_DIR=$(MODELS_DIR)
INTEGRATION_FLAGS := $(INTEGRATION_FEATURE) --no-fail-fast $(CARGO_FLAGS) -- --nocapture --test-threads=1

test-integration:
	$(INTEGRATION_ENV) $(CORE_TEST) $(foreach t,$(INTEGRATION_TESTS),--test $(call test_bin,$(t))) $(INTEGRATION_FLAGS)

define integration_rule
.PHONY: test-$(1)
test-$(1):
	$$(INTEGRATION_ENV) $$(CORE_TEST) --test $(2) $$(INTEGRATION_FLAGS)
endef
$(foreach t,$(INTEGRATION_TESTS),$(eval $(call integration_rule,$(call test_name,$(t)),$(call test_bin,$(t)))))

# End to end: the full pipeline with real models.
test-e2e:
	$(INTEGRATION_ENV) \
	VOICEKIT_CONFIG=$(LOCAL_CONFIG) \
	VOICEKIT_HELLO=$(PWD)/$(HELLO_WAV) \
	$(CARGO) test -p e2e --test pipeline --release \
	    $(INTEGRATION_FEATURE) $(CARGO_FLAGS) -- --nocapture

# Unit, integration and end to end.
test-all: test test-integration test-e2e

# Tests for the Python scripts (registry checker, init_config.sh). No network.
test-scripts:
	python3 -m unittest discover -s scripts/tests -v

# Check models.toml against Hugging Face (needs network; CI runs it too).
check-models:
	python3 scripts/check_models.py --registry $(REGISTRY)

# Fixtures and models

fixtures: $(HELLO_WAV)

# Regenerate whenever the script or the paradee model changes.
$(HELLO_WAV): scripts/generate_fixtures.py models/paradee/onnx/paradee_int8.onnx
	@mkdir -p $(FIXTURE_DIR)
	PIP_BREAK_SYSTEM_PACKAGES=1 python3 scripts/generate_fixtures.py \
	    --out-dir     $(FIXTURE_DIR) \
	    --sample-rate $(SAMPLE_RATE) \
	    --duration    $(DURATION_SECS)

models:
	docker compose run --rm model-init

models-clean:
	rm -rf models/

# Run locally (not Docker): uses the local config and model paths.

SERVER_ARGS := --config $(LOCAL_CONFIG) --registry $(REGISTRY) --models-dir $(MODELS_DIR)

run: build-server
	RUST_LOG=info ./target/release/voicekit-server $(SERVER_ARGS)

run-dev:
	RUST_LOG=debug $(CARGO) run -p voicekit-server -- $(SERVER_ARGS)

# Probes: try one stage, or the whole pipeline, by hand.

PROBE = $(CARGO) run --release -p voicekit-probe --
PROBE_ARGS = --config $(LOCAL_CONFIG) --registry $(REGISTRY) --models-dir $(MODELS_DIR)
TEXT ?= Hello, this is a test of the Voicekit text to speech engine.

# Speak, see the transcript. Each utterance is saved to probe-out/.
probe-stt:
	$(PROBE) stt $(PROBE_ARGS)

# Chat in the terminal; prints the exact text the model receives.
probe-llm:
	$(PROBE) llm --show-prompt $(PROBE_ARGS)

# Speak text through the speakers. usage: make probe-tts TEXT="Hello there"
probe-tts:
	$(PROBE) tts "$(TEXT)" $(PROBE_ARGS)

# Full pipeline: mic -> STT -> LLM -> TTS -> speakers.
probe-loop:
	$(PROBE) loop --show-prompt $(PROBE_ARGS)

# Compare LLM thread counts. Run as: make probe-bench-threads 2>/dev/null
probe-bench-threads:
	$(PROBE) llm --bench-threads 1,2,3,4 --bench-threads-batch 2,4 $(PROBE_ARGS)

# Clean

clean:
	$(CARGO) clean

clean-fixtures:
	rm -f $(FIXTURE_DIR)/*.wav $(FIXTURE_DIR)/*.bin

clean-orphans:
	docker compose down --remove-orphans

# Docker image

IMAGE := ghcr.io/festuskipkoech/voicekit

docker-build:
	docker build -t $(IMAGE):latest .

docker-push:
	docker push $(IMAGE):latest

docker-release: docker-build docker-push

# Python SDK

PY_SDK_DIR := sdks/voicekit-py
PY := cd $(PY_SDK_DIR) && uv

py-install:
	$(PY) sync

py-test: py-install
	$(PY) run pytest

py-lint:
	$(PY) run ruff check .

py-fmt:
	$(PY) run ruff format .

py-fmt-check:
	$(PY) run ruff format --check .

# CI: no model files needed.
ci: fmt-check lint test test-scripts py-fmt-check py-lint py-test

# Every target, one per line.
help:
	@($(MAKE) -pRrq -f $(firstword $(MAKEFILE_LIST)) : 2>/dev/null || true) \
	    | awk -v RS= -F: '/^# File/,/^# Finished Make data base/ {if ($$1 !~ "^[#.%$$/]") print $$1}' \
	    | grep -E '^[a-z][a-z0-9-]*$$' | sort -u | sed 's/^/  /'
