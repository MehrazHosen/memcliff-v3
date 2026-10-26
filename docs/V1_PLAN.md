# MemCliff V1 plan (course scope)

Goal: a complete COMP 755 final project. A real measurement from our own runs, a clear
explanation of it, and a report.

## Checklist

| # | Step | Who | Status |
| --- | --- | --- | --- |
| 0a | Check syllabus / course page: deadline, report format and length, individual or group, proposal needed? | Mehraz | to do |
| 0b | Pick the machine: course VM if the course gives one, otherwise the lab workstation | Mehraz | to do |
| 1 | Repo, docs, Dockerfile, runner, analysis code, unit tests | Claude | done |
| 2 | Smoke test of the whole pipeline (Docker build, memory caps, analysis) on a test machine | Claude | done |
| 3 | Clone the repo on the machine; `python3 -m memcliff.check_env`; push or paste the output | Mehraz | to do |
| 4 | Build the image; download the model | Mehraz | to do |
| 5 | Pilot run (`--pilot`); push results; Claude checks them | Mehraz, then Claude | to do |
| 6 | Full sweep (a few hours, runs alone) | Mehraz | to do |
| 7 | Analysis: figures and the explanation of the curves | Claude | to do |
| 8 | Report: outline and drafts from Claude, final text by Mehraz | both | to do |
| 9 | Final check against the course rules; submit | both | to do |

## Smoke test (step 2, done 2026-10-26)

Run by Claude on a cloud test machine (2 CPUs, cgroup v1, no swap) with a random-weight
test model (0.67 GiB, made by `tools/make_synthetic_model.py`). These numbers are only a check
that the harness works. **They are not results and must not go in the report.**

- Docker build at llama.cpp `b11889`, `llama-bench` with `-lm`, `--repack 0` and `--progress`: works.
- Memory caps, cold page cache (`resident_before_frac` = 0), counters, phase split, OOM detection,
  skipping of caps below a broken point, resume, analysis and figures: all work.
- First look at the mechanism: in `mmap-noswap` mode, speed fell from about 17 to about 1.3 tokens/s
  between 125% and 80% of the model size, and about 0.9x of the model came back from disk for every
  generated token. `anon-noswap` was OOM-killed at 80%.
- On cgroup v1 the per-container disk counter stays at 0, so the analysis uses the refault counters
  ("re-read per token"), which work on both v1 and v2.

## Experiment design

- **Model:** Qwen3-1.7B, Q8_0 GGUF (1.83 GB), official Qwen release. Use Qwen3-4B Q4_K_M
  (2.50 GB) instead if the machine has 8 GB of RAM or more and we want a bigger model.
- **Caps:** no cap, then 150%, 125%, 110%, 100%, 90%, 80%, 70%, 60%, 50%, 40%, 30% of the
  model file size.
- **Modes:** `mmap-noswap` (llama.cpp default), `anon-swap`, `anon-noswap`.
- **Repeats:** 5 fresh containers per point, model file cold before each.
- **Benchmark:** `llama-bench -p 64 -n 32 -r 3 -t 4`, CPU only, repack off.
- **Measured per run:** prompt and generation tokens/s; for each phase: disk bytes read,
  major page faults, file refaults, memory pressure (PSI); peak memory; OOM events.

## What we expect to see (to be tested, not assumed)

1. `mmap-noswap`: speed stays flat until the cap gets close to the model size, then drops
   sharply. Disk bytes per generated token jump toward a full model read, because decoding
   reads every weight in the same order for each token (a known worst case for LRU caches).
2. `anon-swap`: drops at a similar point, but through swap-in and swap-out instead of
   re-reading the model file.
3. `anon-noswap`: OOM kill once the cap is below the footprint.

## Report outline (draft)

1. Introduction: why memory limits matter for local LLMs (laptops, edge devices, shared servers)
2. Background: page cache and mmap, anonymous memory and swap, cgroup v2 memory limits
3. Setup: machine, model, llama.cpp build, Docker settings, the three modes
4. Method: cap sweep, cold cache, counters, repeats
5. Results: the speed curves, disk bytes per token, OOM boundary
6. Explanation: why each curve has its shape, using the counters
7. Limits of this study and future work (V2: dense vs. MoE)
8. Conclusion
