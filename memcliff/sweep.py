"""Run the memory-cap sweep described in a config file.

Usage (from the repo root):
    python3 -m memcliff.sweep --config configs/v1.json --pilot     # short test run
    python3 -m memcliff.sweep --config configs/v1.json             # full run
    python3 -m memcliff.sweep --config configs/v1.json --dry-run   # only print the plan

Results go to results/<experiment>/<hostname>/runs.jsonl (one line per run).
The sweep can be stopped and started again: finished runs are skipped.

Order of runs:
  round 1    for each mode, caps from large to small, so we find where a mode
             breaks (OOM, timeout or too slow) without wasting hours below it
  rounds 2+  the remaining (mode, cap) points in random order, skipping caps
             at or below the point where that mode broke
"""

import argparse
import json
import os
import random
import socket
import sys
import time

from . import bench, hostinfo

MiB = 1024 * 1024


def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    with open(os.path.join(os.path.dirname(path), "models.json")) as f:
        models = json.load(f)
    if cfg["model"] not in models:
        raise SystemExit("model %r is not in configs/models.json" % cfg["model"])
    cfg["model_info"] = models[cfg["model"]]
    return cfg


def resolve_cpus(spec):
    """'auto' = the first 4 CPUs this process may use (or fewer if the machine has fewer)."""
    avail = sorted(os.sched_getaffinity(0))
    if spec == "auto":
        chosen = avail[:4]
    else:
        chosen = []
        for part in str(spec).split(","):
            if "-" in part:
                a, b = part.split("-")
                chosen += list(range(int(a), int(b) + 1))
            else:
                chosen.append(int(part))
        missing = [c for c in chosen if c not in avail]
        if missing:
            raise SystemExit("cpus %s are not available on this machine (available: %s)" % (missing, avail))
    return ",".join(str(c) for c in chosen), len(chosen)


def build_points(cfg, model_bytes, pilot):
    caps_cfg = cfg["caps"]
    fractions = cfg["pilot"]["fractions_of_model"] if pilot else caps_cfg["fractions_of_model"]
    mode_names = cfg["pilot"]["modes"] if pilot else [m["name"] for m in cfg["modes"]]
    modes = [m for m in cfg["modes"] if m["name"] in mode_names]
    caps = []
    if caps_cfg.get("unlimited", True):
        caps.append(("unlimited", None, None))
    for frac in sorted(fractions, reverse=True):
        cap_bytes = int(round(frac * model_bytes / MiB)) * MiB  # whole MiB
        caps.append(("%.2fx" % frac, frac, cap_bytes))
    return modes, caps


def point_key(mode_name, cap_label, repeat):
    return "%s|%s|%d" % (mode_name, cap_label, repeat)


def read_done(path):
    done = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    done[point_key(r["mode"], r["cap_label"], r["repeat"])] = r
    return done


def is_broken(record, min_tps):
    """True if this run shows the mode has reached its limit at this cap."""
    if record["status"] in ("oom", "timeout"):
        return True
    tps = record.get("tg_tps")
    return record["status"] == "ok" and tps is not None and tps < min_tps


def fmt_bytes(b):
    return "unlimited" if b is None else "%.2f GiB" % (b / 1024.0 ** 3)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/v1.json")
    ap.add_argument("--pilot", action="store_true", help="short test run (see 'pilot' in the config)")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and exit")
    ap.add_argument("--max-runs", type=int, default=None, help="stop after this many new runs")
    ap.add_argument("--out", default=None, help="output folder (default: results/<experiment>/<hostname>)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    model_path = os.path.join("models", cfg["model_info"]["file"])
    if not os.path.exists(model_path):
        raise SystemExit("model not found: %s\nrun: python3 -m memcliff.get_model %s" % (model_path, cfg["model"]))
    model_bytes = os.path.getsize(model_path)
    cfg["cpuset"], cfg["threads"] = resolve_cpus(cfg.get("cpus", "auto"))

    repeats = cfg["pilot"]["repeats"] if args.pilot else cfg["repeats"]
    if args.pilot:
        cfg["bench"] = dict(cfg["bench"], **cfg["pilot"].get("bench", {}))
    modes, caps = build_points(cfg, model_bytes, args.pilot)

    host = socket.gethostname()
    exp = cfg["experiment"] + ("-pilot" if args.pilot else "")
    cfg["experiment"] = exp
    out_dir = args.out or os.path.join("results", exp, host)
    runs_path = os.path.join(out_dir, "runs.jsonl")

    info = hostinfo.collect(".", "models")
    swap_ok = (info["swap_total_bytes"] or 0) > 0
    skipped_modes = [m["name"] for m in modes if m["swap"] and not swap_ok]
    if skipped_modes:
        print("NOTE: this machine has no swap, so these modes are skipped: %s" % ", ".join(skipped_modes))
        modes = [m for m in modes if m["name"] not in skipped_modes]

    total = len(modes) * len(caps) * repeats
    print("MemCliff sweep: %s on %s" % (exp, host))
    print("  model   %s (%s)" % (cfg["model_info"]["file"], fmt_bytes(model_bytes)))
    print("  modes   %s" % ", ".join(m["name"] for m in modes))
    print("  caps    %s" % ", ".join("%s=%s" % (c[0], fmt_bytes(c[2])) for c in caps))
    print("  cpus    %s (%d threads), repeats %d, up to %d runs" % (cfg["cpuset"], cfg["threads"], repeats, total))
    print("  output  %s" % runs_path)
    if args.dry_run:
        m, c = modes[0], caps[len(caps) // 2]
        print("\nexample container: docker " + " ".join(bench.build_run_args(
            "memcliff-example", cfg["image"], "models", c[2], m["swap"],
            cfg["swap_budget_mib"] * MiB, cfg["cpuset"])))
        print("example command:   " + " ".join(bench.build_bench_cmd(
            cfg["model_info"]["file"], cfg["bench"], m["load_mode"], cfg["threads"])))
        return 0

    if hostinfo.image_info(cfg["image"]) is None:
        raise SystemExit("Docker image %s not found. Build it first (README step 2)." % cfg["image"])

    os.makedirs(out_dir, exist_ok=True)
    meta_path = os.path.join(out_dir, "meta.json")
    if not os.path.exists(meta_path):
        sha_file = model_path + ".sha256"
        meta = {
            "experiment": exp, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "config": {k: v for k, v in cfg.items()}, "host": info,
            "image": hostinfo.image_info(cfg["image"]),
            "model_sha256": open(sha_file).read().split()[0] if os.path.exists(sha_file) else None,
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

    done = read_done(runs_path)
    broken_at = {m["name"]: None for m in modes}  # highest cap fraction where the mode broke

    def note_broken(mode_name, cap_frac):
        if cap_frac is None:
            cap_frac = float("inf")
        prev = broken_at[mode_name]
        broken_at[mode_name] = cap_frac if prev is None else max(prev, cap_frac)

    def skip_because_broken(mode_name, cap_frac):
        b = broken_at[mode_name]
        frac = float("inf") if cap_frac is None else cap_frac
        return b is not None and frac <= b

    for r in done.values():
        if r["mode"] in broken_at and is_broken(r, cfg["min_tg_tps"]):
            note_broken(r["mode"], r["cap_frac"])

    rng = random.Random(cfg.get("seed", 0))
    n_new, n_errors_in_row, t_sweep = 0, 0, time.time()
    for rnd in range(1, repeats + 1):
        order = [(m, c) for m in modes for c in caps]  # caps are already large -> small
        if rnd > 1:
            rng.shuffle(order)
        for mode, (label, frac, cap_bytes) in order:
            key = point_key(mode["name"], label, rnd)
            if key in done:
                continue
            if skip_because_broken(mode["name"], frac):
                continue
            if args.max_runs is not None and n_new >= args.max_runs:
                print("Stopped after --max-runs %d new runs." % args.max_runs)
                return 0
            point = {"mode": mode, "cap_label": label, "cap_frac": frac, "cap_bytes": cap_bytes,
                     "round": rnd, "repeat": rnd}
            run_id = "%s-%s-%s-r%d-%s" % (exp, mode["name"], label.replace(".", "p"), rnd,
                                          time.strftime("%H%M%S"))
            print("[round %d] %-12s cap %-9s (%s) ..." % (rnd, mode["name"], label, fmt_bytes(cap_bytes)),
                  end="", flush=True)
            try:
                rec = bench.run_point(point, cfg, model_path, run_id, out_dir)
            except bench.SetupError as e:
                print("\n\nSTOPPED: %s\nNothing was recorded for this run. Fix the problem above and "
                      "run the same command again; finished runs are kept." % e)
                return 1
            with open(runs_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            done[key] = rec
            n_new += 1
            tg = rec.get("tg_tps")
            pp = rec.get("pp_tps")
            reread = rec.get("tg_reread_bytes_per_token")
            print(" %-7s tg %s  pp %s  re-read/token %s  (%.0fs)" % (
                rec["status"],
                "%.2f tok/s" % tg if tg is not None else "-",
                "%.1f tok/s" % pp if pp is not None else "-",
                "%.2fx model" % (reread / model_bytes) if reread is not None else "-",
                rec.get("wall_s", 0)))
            if rec["status"] == "error":
                print("   error: %s" % (rec.get("error") or " | ".join(rec.get("stderr_tail", [])[-3:])))
                n_errors_in_row += 1
                if n_errors_in_row >= 3:
                    print("\nSTOPPED: 3 errors in a row. Look at the error lines above and at %s" %
                          os.path.join(out_dir, "logs"))
                    return 1
            else:
                n_errors_in_row = 0
            if is_broken(rec, cfg["min_tg_tps"]):
                note_broken(mode["name"], frac)

    print("Done: %d new runs in %.1f min. Results: %s" % (n_new, (time.time() - t_sweep) / 60, runs_path))
    print("Next: python3 -m memcliff.analyze %s" % out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
