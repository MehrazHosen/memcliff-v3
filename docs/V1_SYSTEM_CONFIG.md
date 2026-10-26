# MemCliff V1: system configuration and resources used

The course instructor asked that the final report document the system configuration and the
resources used, so the results can be reproduced. Everything below comes from
`results/v1-course/ws-26/meta.json` and `runs.jsonl`, which the runner saved automatically.

## Machine

| Item | Value |
| --- | --- |
| Machine | Linux workstation in the NC A&T research lab (hostname `ws-26`, Lambda) |
| CPU | AMD Ryzen Threadripper PRO 5955WX, 16 cores / 32 threads |
| RAM | 125.6 GiB |
| Storage for the model | NVMe SSD (`nvme0n1`), `read_ahead_kb` = 256 |
| Swap | 2 GiB swap file (`/swapfile`), zswap off |
| Operating system | Ubuntu 22.04.5 LTS, Linux kernel 6.8.0-138-generic |
| Memory management | cgroup v2, MGLRU on (`0x0007`), transparent huge pages = `madvise`, `vm.swappiness` = 60, `page-cluster` = 3 |
| Docker | Docker Engine 29.1.3, cgroup driver `systemd`, storage driver `overlayfs` |
| GPU | Present, but not used (CPU-only build) |

## Software

| Item | Value |
| --- | --- |
| llama.cpp | tag `b11889`, commit `d854d98bae598388ecea1ed84396587e5edc326d`, CPU-only build with `GGML_NATIVE=ON` (`docker/Dockerfile`) |
| Docker image | `memcliff-llama:b11889`, base `ubuntu:24.04`, image id `sha256:94c5c689089e...` |
| MemCliff code | commit `60fccf9` plus the Sampler fix that is now commit `a5c3643` |
| Python (host) | 3.10.12, standard library only for the runner |

## Model

| Item | Value |
| --- | --- |
| Model | Qwen3-1.7B, dense, 1.72 B parameters |
| File | `Qwen3-1.7B-Q8_0.gguf`, 1,834,426,016 bytes (1.71 GiB), official Qwen release on Hugging Face |
| SHA-256 | `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a` (verified before the runs) |

## Experiment settings

| Item | Value |
| --- | --- |
| Benchmark | `llama-bench -p 64 -n 32 -r 3 -t 4 -ngl 0 --repack 0 -o jsonl --progress` |
| Context | KV cache f16, batch 2048, ubatch 512, flash attention auto |
| CPU use | 4 threads, pinned to CPUs 0-3 (`--cpuset-cpus 0,1,2,3`) |
| Memory modes | `mmap-noswap`: `-lm mmap`, `--memory-swap` = `--memory`; `anon-swap`: `-lm none`, swap allowed; `anon-noswap`: `-lm none`, `--memory-swap` = `--memory` |
| Memory caps | no cap, then 150%, 125%, 110%, 100%, 90%, 80%, 70%, 60%, 50%, 40%, 30% of the model file (2.56 GiB down to 0.51 GiB) |
| Repeats | 5 fresh containers per (mode, cap) point; round 1 from the largest cap down, rounds 2-5 in random order (seed 755) |
| Cold start | The model file was dropped from the page cache before every run (`posix_fadvise DONTNEED`); measured cached fraction before each run: 0 |
| Counters | cgroup v2 `memory.stat`, `memory.events`, `memory.pressure`, `io.stat`, sampled every 0.5 s and at every llama-bench progress line |
| Container network | none (`--network none`) |

## Resources used

| Item | Value |
| --- | --- |
| Runs | 141 (140 completed, 1 OOM kill as expected) |
| Time | 26 Oct 2026, 08:54 to 13:03 UTC, 4.15 hours of run time |
| CPU | 4 threads at a time |
| Memory | at most 2.56 GiB per capped container; up to 3.50 GiB with no cap in the `-lm none` modes (page cache plus the copied weights while loading) |
| Swap | up to about 1.3 GiB of the 2 GiB host swap file in the `anon-swap` mode |
| Disk | 1.83 GB model file, the Docker image, and about 5 MB of results (raw records, time series, logs) |
