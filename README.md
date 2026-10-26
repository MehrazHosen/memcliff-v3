# MemCliff

**How local LLMs slow down under memory pressure.**

MemCliff runs a small LLM with [llama.cpp](https://github.com/ggml-org/llama.cpp) inside a Docker
container, limits the container's memory step by step, and measures how fast the model still runs.
It also reads the Linux kernel's own counters (page faults, disk reads, memory pressure) so we can
explain *why* the speed drops, not only *that* it drops.

The project has two versions:

- **V1 (course scope):** COMP 755 Advanced Operating Systems final project. One dense model,
  one memory sweep, three memory modes. See [docs/V1_PLAN.md](docs/V1_PLAN.md).
- **V2 (research scope):** dense vs. Mixture-of-Experts models under the same memory caps.
  Starts after V1 is done.

## What one experiment does

1. Drop the model file from the page cache, so every run starts cold.
2. Start a container with a memory cap (`docker run --memory ...`).
3. Run `llama-bench` inside it: prompt processing, then token generation.
4. While it runs, read the container's cgroup counters every 0.5 s.
5. Save tokens/s and the counters for each phase as one line in `runs.jsonl`.

It does this for many caps (from 150% of the model file size down to 30%) and three memory modes:

| Mode | What happens to the model weights |
| --- | --- |
| `mmap-noswap` | llama.cpp default. Weights stay as file pages in the page cache. Under pressure the kernel drops them and reads them again from disk. No swap. |
| `anon-swap` | Weights are copied into normal (anonymous) memory. Under pressure they go to swap. |
| `anon-noswap` | Weights in anonymous memory and no swap. Below the footprint the container is killed (OOM). |

## How to run

You need a Linux machine (or VM) with Docker. Run every command from the repo root.

**Step 1. Check the machine**

```bash
python3 -m memcliff.check_env
```

Fix anything marked `FAIL`. A `WARN` about swap only means the `anon-swap` mode will be skipped.

**Step 2. Build the llama.cpp image** (about 5-10 minutes, once per machine)

```bash
docker build -t memcliff-llama:b11889 -f docker/Dockerfile .
```

**Step 3. Download the model** (1.8 GB)

```bash
python3 -m memcliff.get_model qwen3-1.7b-q8_0
```

**Step 4. Pilot run** (about 15-30 minutes)

```bash
python3 -m memcliff.sweep --config configs/v1.json --pilot
```

This runs a few points only, to check that everything works. Look at the printed lines:
`ok` with a tokens/s number means the run worked.

**Step 5. Full run** (a few hours; it keeps going if you log out)

```bash
nohup python3 -m memcliff.sweep --config configs/v1.json > sweep.log 2>&1 &
tail -f sweep.log      # watch progress; Ctrl+C stops watching, not the sweep
```

If it stops for any reason, run the same command again. Finished runs are skipped.

**Step 6. Summary and figures**

```bash
python3 -m venv .venv && .venv/bin/pip install matplotlib     # once
.venv/bin/python -m memcliff.analyze results/v1-course/$(hostname)
```

(A venv is needed on Ubuntu 23.04 and newer, where plain `pip install` is blocked.)

**Step 7. Save the results to GitHub**

```bash
git add results/
git commit -m "V1 results from $(hostname)"
git push
```

## Adding swap (only for the `anon-swap` mode)

Needs sudo. Only do this on a machine where you are allowed to change system settings.

```bash
sudo fallocate -l 8G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
```

## Repo layout

```
configs/      experiment settings (v1.json) and the model list (models.json)
docker/       Dockerfile for the pinned llama.cpp build
memcliff/     the Python code (standard library only, except analyze.py)
tests/        unit tests: python3 -m unittest discover tests
tools/        helpers for testing (a random-weight model generator)
results/      measurements, committed to git
docs/         plans and notes
models/       downloaded models (not committed)
```
