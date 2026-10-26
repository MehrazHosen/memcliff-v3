# CLAUDE.md: MemCliff project context

Read this first. It holds the decisions made so far, so any Claude session (here in
VS Code or elsewhere) can continue the work without the earlier chat.

## The project

MemCliff measures how local LLM inference slows down when the memory it may use shrinks,
and explains the slowdown with Linux kernel counters. Owner: **Mehraz** (first-year CS PhD
student, ML/LLM background). Claude leads the technical work; Mehraz runs the experiments.

- **V1, course scope (current):** final project for COMP 755 Advanced Operating Systems,
  based on the course's "Project 6: Local LLM Throughput Under Memory Pressure"
  (llama.cpp + `docker run --memory`, measure tokens/s as memory shrinks and swapping begins).
  About 15-20 hours of Mehraz's time. Plan and status: `docs/V1_PLAN.md`.
- **V2, research scope (after V1):** same harness, dense vs. Mixture-of-Experts models
  (e.g. OLMoE-1B-7B, gpt-oss-20b, Qwen3-30B-A3B) under equal cgroup caps. The open question:
  does a dense model fall off a cliff while an MoE model slows down gently, and which kernel
  behaviour explains each curve? Closest prior work: FlexInfer (arXiv 2503.03777, dense only,
  tokens/s only) and Si et al. (arXiv 2608.12103, MoE page-cache replay on a server, no dense).

## How to talk with Mehraz

- In chat: simple Bangla + English mix, short sentences, no complicated words.
- In code, docs and the report: simple, plain English.
- Only ask him to act when a step needs his machine, his permission or his decision.
  Give exact commands to copy.

## Hard rules

1. **Real measurements only.** Every number in `results/` must come from a run on Mehraz's
   machine. Never invent, edit or "fix" values in `runs.jsonl`. A bad run is re-run, not edited.
2. **Report and AI use.** The instructor (Dr. Siddula) allows AI help for writing the report,
   as long as it is simple, easy to understand and accurate. Mehraz reviews and approves every
   line and must be able to explain it. Every number in the report must trace back to `results/`.
3. **Shared machines.** On a lab workstation, do not change system settings (swap, sysctl,
   kernel options) and do not use the global `drop_caches` without asking Mehraz first.
   The default page-cache method (`"page_cache": "file"`) only touches the model file.
4. Never commit model files (`*.gguf`). Do commit `results/`.
5. Keep the runner (`memcliff/` except `analyze.py`) standard-library only, so it works on a
   fresh VM without pip.

## Key technical decisions (and why)

| Decision | Why |
| --- | --- |
| llama.cpp pinned to tag `b11889`, CPU-only build (`docker/Dockerfile`) | Same code for every run; a RAM cap does not limit GPU memory, so CPU-only keeps the experiment honest. |
| Three modes: `mmap-noswap`, `anon-swap` (`-lm none` + swap), `anon-noswap` | In llama.cpp's default mmap mode the weights are **file pages**: under a cap they are dropped and re-read from the GGUF file, **not swapped**. Only anonymous memory (KV cache, buffers, or weights with `-lm none`) can go to swap. The course text says "as swapping begins"; the report must name the two mechanisms correctly. |
| `--repack 0` in every run | Weight repacking copies weights into anonymous buffers, which would hide the mmap behaviour. |
| `--memory-swap` always set | If it is left out and the host has swap, Docker silently adds swap equal to `--memory`. |
| Model file evicted from the page cache before every run (`posix_fadvise DONTNEED`) | Linux charges a cached page to the cgroup that first read it. A warm host cache would let the container run "for free" under its cap. Each record stores `resident_before_frac` (should be about 0). |
| Container runs `sleep infinity`; `llama-bench` runs via `docker exec` | The cgroup stays alive after the benchmark ends, so the final counters can be read. |
| Phases split with `llama-bench --progress` lines | A counter snapshot is taken at each progress line, so load, prompt and generation get their own deltas. `tg_bytes_per_token` = disk bytes read during timed generation / generated tokens. |
| Round 1 goes from the largest cap down and stops a mode once it breaks (OOM, timeout, or below `min_tg_tps`); later rounds are shuffled | Saves hours at hopeless caps; random order in later rounds avoids time-of-day bias. |

## Layout

```
configs/v1.json        V1 experiment settings     configs/models.json  model list + sha256
docker/Dockerfile      pinned llama.cpp image
memcliff/check_env.py  machine check               memcliff/get_model.py  download + verify
memcliff/sweep.py      runs the sweep              memcliff/bench.py      one run (docker + counters)
memcliff/cgroup.py     cgroup v2 (and v1) readers  memcliff/pagecache.py  evict / measure cache
memcliff/analyze.py    summary.csv + figures       memcliff/hostinfo.py   machine facts
tests/                 unit tests (no Docker needed)
tools/make_synthetic_model.py   random-weight GGUF, ONLY for testing the harness
results/<experiment>/<hostname>/  runs.jsonl, meta.json, timeseries/, logs/, summary.csv, figures/
```

## Commands

```bash
python3 -m unittest discover tests                          # quick self-test
python3 -m memcliff.check_env                               # machine check
docker build -t memcliff-llama:b11889 -f docker/Dockerfile .
python3 -m memcliff.get_model qwen3-1.7b-q8_0
python3 -m memcliff.sweep --config configs/v1.json --dry-run
python3 -m memcliff.sweep --config configs/v1.json --pilot
nohup python3 -m memcliff.sweep --config configs/v1.json > sweep.log 2>&1 &
python3 -m memcliff.analyze results/v1-course/$(hostname)
```

## Sanity checks after a pilot or full run

- `resident_before_frac` is close to 0 in every record.
- The `unlimited` runs of one mode agree within a few percent.
- `mmap-noswap`: `tg_bytes_per_token` is about 0 when the cap is well above the model size,
  and grows as the cap shrinks. If it stays 0 at small caps, the page cache was not cold
  or the cap did not apply: check `mem_max` in the record.
- `anon-noswap`: status `oom` below the footprint.
- `cgroup_version` is 2 (v1 works but has no pressure numbers).

## Status

See `docs/V1_PLAN.md` for the checklist. Update it when a step is done.
