# Conformance expectation files Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the Vulkan must-pass list on the phone in fractions and fail on any result that differs from files in this repository.

**Architecture:** A host program selects a fraction, stages everything in a new directory under `/tmp` on the phone, starts `deqp-runner` under a guard script and judges the results. The guard stops the run at the first new kernel GPU fault or device core dump. `deqp-runner` compares with the expectation files; the host program applies the stricter rules that `deqp-runner` does not have.

**Tech Stack:** Python standard library through `uv`, POSIX shell (BusyBox on the phone), `deqp-runner` 0.24.0, VK-GL-CTS `bd3cef04`.

**Spec:** `docs/superpowers/specs/2026-12-21-a5vk-openbuild-30fps-design.md`, item 1; issue #9.

## Global Constraints

- The repository is public: no addresses, host names or host paths in code, documents or evidence.
- The installed runtime is never used or changed. A run uses a staged driver, shim and worker.
- Each phone run needs the operator's approval.
- Expectation files use Mesa's format. Each skip has a written reason.
- Any result that differs from the files fails the run, including an unexpected pass.

## Facts that shape the design

- The must-pass list has 3,214,543 cases. The host selects a fraction by the SHA-256 of the case name, so a list update does not move other cases between fractions, and the phone does not load the full list.
- `deqp-runner` counts a new flake as a success. The host counts it as a difference.
- `deqp-runner` writes `results.csv` only at the end and continues after a GPU hang. The guard stops it and keeps the QPA log that names the last case.
- The five integer formats that "lose the device" get `ERROR_FEATURE_NOT_PRESENT` from the driver. The kernel log stays clean. They are not GPU hangs.

## Review Focus

- The SSH connection drops during a run: the run continues and the host picks it up again.
- The phone restarts during a run: the run is reported as incomplete, never as a pass.
- Fewer results than requested cases: the run fails.
- An older device core dump is present at the start: the run does not start.
- A name in an expectation file is not in the must-pass list: the host check fails.

### Task 1: Host program (`graphics/a5vk/cts-suite.py`)

- [x] Tests in `graphics/a5vk/test-cts-suite.py`: `select` (fractions are disjoint and complete), `parse_expectations`, `check_expectations`, `judge` (each `deqp-runner` status, missing and unrequested cases), staged manifest, and a complete run with SSH mocked.
- [x] Implement `check` (host only) and `run`. Exit codes: 0 match, 1 differs, 2 incomplete or not started.

### Task 2: Guard and wrapper (`graphics/a5vk/cts/run-guarded.sh`, `deqp-wrapper.sh`)

- [x] Tests run the real scripts with a fake `dmesg` and a temporary core dump directory: completion, kernel fault, core dump copy, old core dump, time budget, process group killed.
- [x] Implement. Status file line: `completed RC`, `kernel-fault`, `devcoredump`, `budget`, or `refused REASON`.

### Task 3: Expectation files (`graphics/a5vk/cts/`)

- [x] `a5vk-fails.txt` from the recorded per-case results of 2026-12-21, `a5vk-flakes.txt` empty, `a5vk-skips.txt` with reasons, `suite.toml`, `smoke.txt` (the old 49 cases).
- [x] `cts-suite.py check` passes against the full must-pass list.

### Task 4: Runner build, CI and documents

- [x] `cts/build-runner.sh` cross-builds the pinned `deqp-runner`.
- [x] CI runs the tests. `cts-run.py`, `test-cts-run.py` and `cts-baseline.txt` are removed.
- [x] `docs/a5vk-debugging.md` describes the new procedure.

### Task 5: On the phone (needs approval)

- [ ] Smoke list, then a timing run of 1/1000, then fractions. Commit new expectations with their evidence.
