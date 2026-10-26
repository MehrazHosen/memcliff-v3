"""Run llama-bench once inside a memory-capped Docker container and record what happened.

One "run" = one fresh container:
  1. make the model file cold in the page cache
  2. start a container with the memory cap and "sleep infinity"
  3. docker exec llama-bench inside it, while
       - a sampler thread reads the container's cgroup counters every few hundred ms
       - a stderr reader takes an extra snapshot at every llama-bench progress line,
         so we know the counters at the start/end of each phase (load, prompt, generation)
  4. read the final counters, then remove the container

Everything goes into one JSON record per run.
"""

import csv
import json
import os
import re
import subprocess
import threading
import time

from . import cgroup as cg
from . import pagecache

PROGRESS_RE = re.compile(r"llama-bench: benchmark (\d+)/(\d+): (.+?)\s*$")


# ---------------------------------------------------------------- docker helpers

class SetupError(RuntimeError):
    """The container could not be started. The sweep stops instead of recording bad runs."""

def docker(args, timeout=120, check=True):
    return subprocess.run(["docker"] + list(args), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, timeout=timeout, check=check)


def remove_container(name):
    try:
        docker(["rm", "-f", name], timeout=60, check=False)
    except subprocess.TimeoutExpired:
        pass


def container_pid(name, tries=50):
    for _ in range(tries):
        out = docker(["inspect", "-f", "{{.State.Pid}}", name], check=False).stdout.strip()
        if out.isdigit() and int(out) > 0:
            return int(out)
        time.sleep(0.1)
    raise RuntimeError("container %s did not start" % name)


def build_run_args(name, image, model_dir, cap_bytes, swap, swap_budget_bytes, cpuset, memlock=False):
    """docker run arguments for one capped container (kept separate so it can be tested)."""
    args = ["run", "-d", "--name", name, "--network", "none",
            "--label", "org.memcliff.run=1",
            "-v", "%s:/models:ro" % os.path.abspath(model_dir)]
    if memlock:
        # Only the mlock load modes need this; some hosts do not allow it.
        args += ["--ulimit", "memlock=-1:-1"]
    if cpuset:
        args += ["--cpuset-cpus", cpuset]
    if cap_bytes is not None:
        args += ["--memory", str(int(cap_bytes))]
        # Always set --memory-swap. If it is left out, Docker silently gives the
        # container extra swap equal to --memory whenever the host has swap.
        if swap:
            args += ["--memory-swap", str(int(cap_bytes + swap_budget_bytes))]
        else:
            args += ["--memory-swap", str(int(cap_bytes))]
    args += [image, "sleep", "infinity"]
    return args


def build_bench_cmd(model_file, bench, load_mode, threads):
    """llama-bench command line run inside the container."""
    cmd = ["llama-bench",
           "-m", "/models/" + model_file,
           "-p", str(bench["n_prompt"]),
           "-n", str(bench["n_gen"]),
           "-r", str(bench["reps"]),
           "-t", str(threads),
           "-ngl", "0",
           "-lm", load_mode,
           # Repacking copies weights into private (anonymous) memory. Turn it off so
           # that in mmap mode the weights really stay as file pages in the page cache.
           "--repack", "0",
           "-o", "jsonl",
           "--progress"]
    cmd += [str(a) for a in bench.get("extra_args", [])]
    return cmd


# ---------------------------------------------------------------- sampling

class Sampler(threading.Thread):
    """Reads light cgroup snapshots at a fixed interval until stopped."""

    def __init__(self, cgroup, interval):
        threading.Thread.__init__(self, daemon=True)
        self.cgroup = cgroup
        self.interval = interval
        self.rows = []
        self._stop_event = threading.Event()

    def run(self):
        while not self._stop_event.is_set():
            try:
                self.rows.append(self.cgroup.snapshot(light=True))
            except Exception:
                pass
            self._stop_event.wait(self.interval)

    def stop(self):
        self._stop_event.set()
        self.join(timeout=5)


def write_timeseries(path, rows, t0):
    cols = ["t_s", "mem_current", "swap_current", "anon", "file", "file_mapped",
            "pgmajfault", "workingset_refault_file", "workingset_refault_anon",
            "rbytes", "psi_some_us", "psi_full_us"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for s in rows:
            st = s["stat"]
            w.writerow([round(s["t"] - t0, 3), s.get("mem_current"), s.get("swap_current"),
                        st.get("anon"), st.get("file"), st.get("file_mapped"),
                        st.get("pgmajfault", st.get("total_pgmajfault")),
                        st.get("workingset_refault_file"), st.get("workingset_refault_anon"),
                        s["io"].get("rbytes"), s["psi"].get("some_total_us"),
                        s["psi"].get("full_total_us")])


# ---------------------------------------------------------------- phases

def derive_phases(s0, markers, s_end, n_prompt, n_gen, reps):
    """Split the run into phases using llama-bench progress lines.

    markers: list of {"bench": i, "of": n, "what": text, "snap": snapshot} in time order.
    Returns {"load": delta, "pp": delta, "tg": delta} with token counts for pp and tg.
    "pp" and "tg" cover only the timed repetitions (not warmup).
    """
    phases = {}
    if s0 is None or s_end is None:
        return phases

    def boundary_after(i):
        """Snapshot of the first marker after index i that starts a new benchmark, or the end."""
        for m in markers[i + 1:]:
            if m["what"] == "starting":
                return m["snap"]
        return s_end

    first_work = next((m for m in markers if m["what"] != "starting"), None)
    if first_work is not None:
        phases["load"] = cg.delta(s0, first_work["snap"])

    for i, m in enumerate(markers):
        if m["what"].startswith("prompt run 1/") and "pp" not in phases:
            d = cg.delta(m["snap"], boundary_after(i))
            if d is not None:
                d["tokens"] = n_prompt * reps
                phases["pp"] = d
        if m["what"].startswith("generation run 1/") and "tg" not in phases:
            d = cg.delta(m["snap"], boundary_after(i))
            if d is not None:
                d["tokens"] = n_gen * reps
                phases["tg"] = d
    return phases


def parse_bench_output(lines):
    """Pick the prompt (pp) and generation (tg) results out of llama-bench jsonl output."""
    results = []
    for line in lines:
        line = line.strip()
        if line.startswith("{"):
            try:
                results.append(json.loads(line))
            except ValueError:
                pass
    pp = next((r for r in results if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0), None)
    tg = next((r for r in results if r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0), None)
    return results, pp, tg


def per_token(phase, key):
    if not phase or not phase.get("tokens") or phase.get(key) is None:
        return None
    return phase[key] / float(phase["tokens"])


# ---------------------------------------------------------------- one run

def run_point(point, cfg, model_path, run_id, out_dir, log=print):
    """Run one measurement point. Returns a JSON-serialisable record."""
    mode = point["mode"]
    bench = cfg["bench"]
    name = "memcliff-" + run_id
    model_dir, model_file = os.path.split(os.path.abspath(model_path))

    record = {
        "run_id": run_id,
        "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "experiment": cfg["experiment"],
        "mode": mode["name"],
        "load_mode": mode["load_mode"],
        "swap_allowed": bool(mode["swap"]),
        "cap_label": point["cap_label"],
        "cap_frac": point["cap_frac"],
        "cap_bytes": point["cap_bytes"],
        "model_file": model_file,
        "model_bytes": os.path.getsize(model_path),
        "round": point["round"],
        "repeat": point["repeat"],
        "threads": cfg["threads"],
        "cpuset": cfg["cpuset"],
        "bench_params": {k: bench[k] for k in ("n_prompt", "n_gen", "reps")},
    }

    record["resident_before_frac"] = pagecache.make_cold(model_path, cfg.get("page_cache", "file"))

    run_args = build_run_args(name, cfg["image"], model_dir, point["cap_bytes"], mode["swap"],
                              cfg["swap_budget_mib"] * 1024 * 1024, cfg["cpuset"],
                              memlock="mlock" in mode["load_mode"])
    record["docker_run_args"] = run_args
    cmd = build_bench_cmd(model_file, bench, mode["load_mode"], cfg["threads"])
    record["bench_cmd"] = cmd

    stdout_lines, stderr_lines, markers = [], [], []
    sampler = None
    t_start = time.time()
    try:
        started = docker(run_args, check=False)
        if started.returncode != 0:
            raise SetupError("docker run failed: " + (started.stderr or started.stdout).strip()[-500:])
        cid = started.stdout.strip()
        try:
            pid = container_pid(name)
            cgroup = cg.ContainerCgroup(pid, cid)
        except Exception as e:
            raise SetupError("could not find the container's cgroup: %s" % e)
        record["cgroup_version"] = cgroup.version
        s0 = cgroup.snapshot()
        sampler = Sampler(cgroup, cfg.get("sample_interval_s", 0.5))
        sampler.start()

        proc = subprocess.Popen(["docker", "exec", name] + cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, universal_newlines=True, bufsize=1)

        def read_stdout():
            for line in proc.stdout:
                stdout_lines.append(line)

        def read_stderr():
            for line in proc.stderr:
                now = time.time()
                stderr_lines.append("%8.3f %s" % (now - t_start, line.rstrip("\n")))
                m = PROGRESS_RE.search(line)
                if m:
                    try:
                        snap = cgroup.snapshot()
                    except Exception:
                        snap = None
                    markers.append({"bench": int(m.group(1)), "of": int(m.group(2)),
                                    "what": m.group(3), "t": now, "snap": snap})

        readers = [threading.Thread(target=read_stdout, daemon=True),
                   threading.Thread(target=read_stderr, daemon=True)]
        for r in readers:
            r.start()

        timed_out = False
        try:
            proc.wait(timeout=cfg["timeout_s"])
        except subprocess.TimeoutExpired:
            timed_out = True

        # Read the final counters while the cgroup still exists.
        s_end = cgroup.snapshot()
        if timed_out:
            docker(["kill", name], check=False)
            proc.wait(timeout=60)
        for r in readers:
            r.join(timeout=10)
        sampler.stop()

        record["wall_s"] = round(time.time() - t_start, 3)
        record["exit_code"] = proc.returncode
        ev0, ev1 = s0.get("events", {}), s_end.get("events", {})
        record["events_delta"] = {k: ev1.get(k, 0) - ev0.get(k, 0) for k in set(ev0) | set(ev1)}
        record["mem_peak"] = s_end.get("mem_peak")
        record["mem_max"] = s_end.get("mem_max")
        record["swap_max"] = s_end.get("swap_max")
        record["stat_end"] = s_end.get("stat")
        record["total"] = cg.delta(s0, s_end)

        results, pp, tg = parse_bench_output(stdout_lines)
        record["bench_results"] = results
        record["pp_tps"] = pp.get("avg_ts") if pp else None
        record["tg_tps"] = tg.get("avg_ts") if tg else None
        record["tg_samples_ts"] = tg.get("samples_ts") if tg else None
        record["llama_build_commit"] = (results[0].get("build_commit") if results else None)

        phases = derive_phases(s0, [m for m in markers if m["snap"] is not None], s_end,
                               bench["n_prompt"], bench["n_gen"], bench["reps"])
        record["phases"] = phases
        tg_phase = phases.get("tg")
        record["tg_bytes_per_token"] = per_token(tg_phase, "rbytes")
        record["tg_majfault_per_token"] = per_token(tg_phase, "pgmajfault")
        record["tg_refault_file_per_token"] = per_token(tg_phase, "workingset_refault_file")
        record["tg_refault_anon_per_token"] = per_token(tg_phase, "workingset_refault_anon")
        # Pages that were evicted and had to come back (from the model file or from swap),
        # converted to bytes. This works even where per-cgroup disk accounting does not.
        page = os.sysconf("SC_PAGE_SIZE")
        record["page_size"] = page
        rf, ra = record["tg_refault_file_per_token"], record["tg_refault_anon_per_token"]
        record["tg_reread_bytes_per_token"] = (None if rf is None and ra is None
                                               else ((rf or 0) + (ra or 0)) * page)
        if tg_phase and tg_phase.get("psi_some_total_us") is not None and tg_phase["duration_s"] > 0:
            record["tg_psi_some_frac"] = tg_phase["psi_some_total_us"] / 1e6 / tg_phase["duration_s"]
            record["tg_psi_full_frac"] = tg_phase["psi_full_total_us"] / 1e6 / tg_phase["duration_s"]

        oom_kills = record["events_delta"].get("oom_kill", 0)
        if timed_out:
            record["status"] = "timeout"
        elif oom_kills > 0 or proc.returncode == 137:
            record["status"] = "oom"
        elif proc.returncode == 0 and tg is not None:
            record["status"] = "ok"
        else:
            record["status"] = "error"

        record["markers"] = [{"t_s": round(m["t"] - t_start, 3), "bench": m["bench"], "what": m["what"]}
                             for m in markers]
        record["stderr_tail"] = stderr_lines[-15:]

        ts_dir = os.path.join(out_dir, "timeseries")
        log_dir = os.path.join(out_dir, "logs")
        os.makedirs(ts_dir, exist_ok=True)
        os.makedirs(log_dir, exist_ok=True)
        write_timeseries(os.path.join(ts_dir, run_id + ".csv"), sampler.rows, t_start)
        with open(os.path.join(log_dir, run_id + ".log"), "w") as f:
            f.write("\n".join(stderr_lines) + "\n")
    except SetupError:
        remove_container(name)
        raise
    except Exception as e:  # keep the sweep going; the record says what broke
        record["status"] = "error"
        record["error"] = "%s: %s" % (type(e).__name__, e)
        record["stderr_tail"] = stderr_lines[-15:]
        record.setdefault("wall_s", round(time.time() - t_start, 3))
    finally:
        if sampler is not None and sampler.is_alive():
            sampler.stop()
        remove_container(name)
    return record
