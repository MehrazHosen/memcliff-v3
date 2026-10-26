# MemCliff V1 findings (analysis notes)

These are Claude's analysis notes on the V1 results, written as input for the report.
They are not the report itself: Mehraz writes the report in his own words.

**Data:** `results/v1-course/ws-26/` (141 runs, 26 Oct 2026). Summary table: `summary.csv`.
Figures: `figures/tg_speed.png`, `figures/tg_reread.png`, `figures/pp_speed.png`.

**Setup:** lab workstation ws-26 (AMD Threadripper PRO 5955WX, 125.6 GiB RAM, NVMe SSD,
Linux 6.8, cgroup v2, MGLRU on, 2 GiB swap file). Qwen3-1.7B, Q8_0 GGUF (1.71 GiB).
llama.cpp `b11889`, CPU only, 4 threads, repack off. `llama-bench -p 64 -n 32 -r 3`.
Every point was run 5 times in a fresh container, with the model file cold before each run.

## The main result in one sentence

Generation speed does not change at all until the cap is about 10% above the model size,
then it falls off a cliff: in llama.cpp's default mode, once the cap is below about 80% of the
model, **the whole model is read again from disk for every new token**, even though most of it
could stay in memory.

## Key numbers

| Mode | Cap (x model size) | Generation (tokens/s) | Prompt (tokens/s) | Read from disk per token (x model) | Written to disk per token (x model) |
| --- | --- | --- | --- | --- | --- |
| all three | no cap to 1.10 | 23.0 | 133 | 0 | 0 |
| mmap, no swap (default) | 1.00 | 1.99 | 77 | 0.39 | 0 |
| mmap, no swap (default) | 0.90 | 1.64 | 71 | 0.57 | 0 |
| mmap, no swap (default) | 0.80 | 1.14 | 69 | 0.97 | 0 |
| mmap, no swap (default) | 0.70 to 0.30 | 1.12 to 1.13 | 58 | 1.00 | 0 |
| anonymous + swap | 1.00 | 7.88 | 70 | 0.01 | 0.004 |
| anonymous + swap | 0.90 | 0.59 | 26 | 0.50 | 0.26 |
| anonymous + swap | 0.80 to 0.30 | 0.29 to 0.32 | 16 to 18 | 1.00 | 0.59 to 1.00 |
| anonymous, no swap | 1.00 | OOM kill | - | - | - |

All values are medians of 5 runs. The spread is small: the coefficient of variation of
generation speed is at most 3.3% at any point. "Read from disk per token" comes from the
kernel's refault counter and matches the cgroup's own disk-read counter (`io.stat`).

## What each finding means

1. **No slowdown while the model fits.** From no cap down to 110% of the model size, all three
   modes run at 23.0 tokens/s. The run needs about 0.09 GiB on top of the weights (compute
   buffers, KV cache), so the real footprint is about 1.80 GiB, or 1.05x the model file.

2. **The cliff is sharp.** In the default mode, going from 110% to 100% cuts generation speed
   from 23.0 to 2.0 tokens/s (11.6 times slower). Below 80% it stays flat at about 1.13 tokens/s
   (20 times slower than no cap).

3. **The kernel re-reads far more than it needs to.** At a 100% cap only about 5% of the model
   does not fit, yet 39% of the model is read again for every token, about 7 times more than
   the missing part. Below 80% the whole model is read every token. A cache that kept a fixed
   part of the model in memory would only re-read the part that does not fit (the dotted line in
   `tg_reread.png`). Likely reason: token generation reads every weight in the same order for
   each token. For a recency-based cache (LRU), this loop is the textbook worst case: the page
   it throws out is always the one that will be needed soonest. Readahead makes it worse: each
   major page fault brought in about 52 pages (3,351 faults and 176,225 refaulted pages per
   token at the 100% cap), which pushes other needed pages out.

4. **Once the model is re-read every token, speed is set by the disk.** 1.12 tokens/s x 1.70 GiB
   is about 1.9 GiB/s, close to what the NVMe drive can deliver. CPU speed no longer matters.

5. **Swap is gentler at first, then much worse.** At the 100% cap, swap mode keeps 7.9 tokens/s:
   the kernel swapped out memory that was not needed every token, so only 1% of the model came
   back per token. Below 90% it drops to about 0.30 tokens/s, 3.8 times slower than the default
   mode, because swap has to write pages out (0.6 to 1.0x the model per token) and read them back,
   while the default mode only reads (the weights are clean file pages and never need writing).
   Why the swapped pages are rewritten every time is not proven yet. One possible reason: Linux
   frees the swap copy of a page when swap is getting full (our swap file is only 2 GiB and
   shared with other users), so the page must be written again the next time it is evicted.

6. **Without swap, anonymous weights mean an OOM kill.** With weights loaded into normal memory
   and no swap, the container was killed (exit code 137, `oom_kill` = 1) at the 100% cap. In the
   default mode the same cap only slowed the model down, because file pages can always be dropped.
   This is the "thrash vs. OOM" boundary.

7. **Prompt processing suffers much less than generation.** In the default mode prompt speed falls
   from 133 to 58 tokens/s (2.3 times), while generation falls 20 times. A prompt of 64 tokens is
   processed in one batch, so one pass over the weights serves 64 tokens instead of one.

8. **The course's wording needs one correction.** The project text says speed degrades "as
   swapping begins". In llama.cpp's default mode no swapping happens: the weights are file pages,
   so the kernel drops them and reads them again from the model file. Real swapping only happens
   when the weights are in anonymous memory (`--load-mode none`) and swap is available.

## Limits of these results

- One model, one machine, one run of the sweep. The cliff position depends on the footprint, and
  the floor speed depends on the disk.
- The workstation is shared. The 2 GiB swap file and the disk may have been used by others.
- Only the hard limit (`memory.max`) was tested, not the soft limit (`memory.high`).
- MGLRU was on. The classic LRU might behave differently (a possible V2 question).
- The reason for the swap rewrites (point 5) is a hypothesis.
- Five repeats per point; more repeats would give tighter error bars, but the spread is already small.

## Questions for V2 that these results raise

- Does an MoE model, which reads only some experts per token, avoid the "whole model every token" loop?
- How close to the "best possible cache" line can a simple fix get, such as locking part of the
  model in memory (`--load-mode mmap+mlock` on a fraction of layers) or a smaller readahead?
- Does MGLRU off vs. on change the re-read curve?
