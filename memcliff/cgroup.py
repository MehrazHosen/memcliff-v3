"""Read memory, I/O and pressure counters from a container's cgroup.

cgroup v2 (the default on Ubuntu 22.04 and newer) is fully supported.
cgroup v1 gets a best-effort subset: memory use, major faults and bytes read,
but no pressure (PSI) numbers.

All parse_* functions take file text and return plain dicts, so they can be
unit-tested without a real cgroup.
"""

import os
import time

CGROUP_ROOT = "/sys/fs/cgroup"


# ---------------------------------------------------------------- parsers

def parse_flat_keyed(text):
    """Parse 'key value' lines (memory.stat, memory.events) into a dict of ints."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 2:
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return out


def parse_pressure(text):
    """Parse memory.pressure. Returns total stall time in microseconds.

    Example input:
        some avg10=0.00 avg60=0.00 avg300=0.00 total=1234
        full avg10=0.00 avg60=0.00 avg300=0.00 total=567
    """
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if not parts:
            continue
        kind = parts[0]
        for field in parts[1:]:
            if field.startswith("total="):
                out[kind + "_total_us"] = int(field.split("=", 1)[1])
    return out


def parse_io_stat_v2(text):
    """Parse io.stat (v2) and sum read/write bytes and ops over all devices."""
    totals = {"rbytes": 0, "wbytes": 0, "rios": 0, "wios": 0}
    for line in text.splitlines():
        for field in line.split()[1:]:
            if "=" not in field:
                continue
            key, value = field.split("=", 1)
            if key in totals:
                try:
                    totals[key] += int(value)
                except ValueError:
                    pass
    return totals


def parse_blkio_v1(bytes_text, ops_text=""):
    """Parse blkio.throttle.io_service_bytes / io_serviced (v1) into v2-style totals."""
    totals = {"rbytes": 0, "wbytes": 0, "rios": 0, "wios": 0}

    def add(text, read_key, write_key):
        for line in text.splitlines():
            parts = line.split()
            # Per-device lines look like "8:0 Read 1234". Skip the "Total" line.
            if len(parts) == 3 and ":" in parts[0]:
                if parts[1] == "Read":
                    totals[read_key] += int(parts[2])
                elif parts[1] == "Write":
                    totals[write_key] += int(parts[2])

    add(bytes_text, "rbytes", "wbytes")
    add(ops_text, "rios", "wios")
    return totals


def parse_proc_cgroup(text, version):
    """Return the cgroup path of a process from /proc/<pid>/cgroup text."""
    lines = [l for l in text.splitlines() if l.strip()]
    if version == 2:
        for line in lines:
            hid, controllers, path = line.split(":", 2)
            if hid == "0" and controllers == "":
                return path
    for line in lines:
        hid, controllers, path = line.split(":", 2)
        if "memory" in controllers.split(","):
            return path
    raise ValueError("no memory cgroup found in /proc/<pid>/cgroup")


# ---------------------------------------------------------------- helpers

def _read(path, default=""):
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return default


def _read_int(path):
    text = _read(path).strip()
    if text in ("", "max"):
        return None
    try:
        return int(text)
    except ValueError:
        return None


def cgroup_version():
    """2 if the unified hierarchy is mounted at /sys/fs/cgroup, else 1."""
    return 2 if os.path.exists(os.path.join(CGROUP_ROOT, "cgroup.controllers")) else 1


# ---------------------------------------------------------------- the reader

class ContainerCgroup:
    """Counters for one container, found from its main process id."""

    def __init__(self, pid, container_id=""):
        self.version = cgroup_version()
        rel = parse_proc_cgroup(_read("/proc/%d/cgroup" % pid), self.version)
        if self.version == 2:
            self.mem_dir = os.path.join(CGROUP_ROOT, rel.lstrip("/"))
            self.io_dir = self.mem_dir
        else:
            self.mem_dir = os.path.join(CGROUP_ROOT, "memory", rel.lstrip("/"))
            self.io_dir = os.path.join(CGROUP_ROOT, "blkio", rel.lstrip("/"))
        if not os.path.isdir(self.mem_dir) and container_id:
            # Some setups (nested cgroup namespaces) hide the real path.
            found = _search_dir(os.path.join(CGROUP_ROOT, "memory" if self.version == 1 else ""),
                                container_id)
            if found:
                self.mem_dir = found
                if self.version == 2:
                    self.io_dir = found
                else:
                    self.io_dir = found.replace(os.path.join(CGROUP_ROOT, "memory"),
                                                os.path.join(CGROUP_ROOT, "blkio"), 1)
        if not os.path.isdir(self.mem_dir):
            raise RuntimeError("cgroup directory not found: %s" % self.mem_dir)

    def snapshot(self, light=False):
        """Read all counters now. light=True skips the slower, rarely needed files."""
        t = time.time()
        if self.version == 2:
            snap = {
                "t": t,
                "mem_current": _read_int(os.path.join(self.mem_dir, "memory.current")),
                "swap_current": _read_int(os.path.join(self.mem_dir, "memory.swap.current")),
                "stat": parse_flat_keyed(_read(os.path.join(self.mem_dir, "memory.stat"))),
                "psi": parse_pressure(_read(os.path.join(self.mem_dir, "memory.pressure"))),
                "io": parse_io_stat_v2(_read(os.path.join(self.io_dir, "io.stat"))),
            }
            if not light:
                snap["mem_peak"] = _read_int(os.path.join(self.mem_dir, "memory.peak"))
                snap["events"] = parse_flat_keyed(_read(os.path.join(self.mem_dir, "memory.events")))
                snap["mem_max"] = _read_int(os.path.join(self.mem_dir, "memory.max"))
                snap["swap_max"] = _read_int(os.path.join(self.mem_dir, "memory.swap.max"))
        else:
            usage = _read_int(os.path.join(self.mem_dir, "memory.usage_in_bytes"))
            memsw = _read_int(os.path.join(self.mem_dir, "memory.memsw.usage_in_bytes"))
            stat = parse_flat_keyed(_read(os.path.join(self.mem_dir, "memory.stat")))
            # Give v1 the v2 key names the analysis expects, when they exist.
            for v2_key, v1_key in (("anon", "rss"), ("file", "cache"), ("file_mapped", "mapped_file")):
                if v2_key not in stat and v1_key in stat:
                    stat[v2_key] = stat[v1_key]
            snap = {
                "t": t,
                "mem_current": usage,
                "swap_current": (memsw - usage) if (memsw is not None and usage is not None) else None,
                "stat": stat,
                "psi": {},
                "io": parse_blkio_v1(
                    _read(os.path.join(self.io_dir, "blkio.throttle.io_service_bytes")),
                    _read(os.path.join(self.io_dir, "blkio.throttle.io_serviced"))),
            }
            if not light:
                snap["mem_peak"] = _read_int(os.path.join(self.mem_dir, "memory.max_usage_in_bytes"))
                oom = parse_flat_keyed(_read(os.path.join(self.mem_dir, "memory.oom_control")))
                snap["events"] = {"oom_kill": oom.get("oom_kill", 0),
                                  "max": _read_int(os.path.join(self.mem_dir, "memory.failcnt")) or 0}
                snap["mem_max"] = _read_int(os.path.join(self.mem_dir, "memory.limit_in_bytes"))
                snap["swap_max"] = None
        return snap


def _search_dir(root, name_part, max_depth=6):
    """Find a directory under root whose name contains name_part (breadth-first)."""
    if not root or not os.path.isdir(root):
        return None
    level = [root]
    for _ in range(max_depth):
        nxt = []
        for d in level:
            try:
                entries = os.listdir(d)
            except OSError:
                continue
            for e in entries:
                p = os.path.join(d, e)
                if os.path.isdir(p):
                    if name_part in e:
                        return p
                    nxt.append(p)
        level = nxt
    return None


# ---------------------------------------------------------------- deltas

# Counters that only grow. The difference between two snapshots is the
# amount that happened in between.
STAT_EVENT_KEYS = (
    "pgfault", "pgmajfault",
    "workingset_refault_file", "workingset_refault_anon",
    "workingset_activate_file", "workingset_activate_anon",
    "pgscan", "pgsteal", "pswpin", "pswpout",
    # cgroup v1 names
    "total_pgmajfault", "total_pgfault",
)


def delta(a, b):
    """What happened between snapshots a (earlier) and b (later)."""
    if a is None or b is None:
        return None
    d = {"duration_s": b["t"] - a["t"]}
    for k in ("rbytes", "wbytes", "rios", "wios"):
        d[k] = b["io"].get(k, 0) - a["io"].get(k, 0)
    for k in STAT_EVENT_KEYS:
        if k in a["stat"] and k in b["stat"]:
            d[k] = b["stat"][k] - a["stat"][k]
    for k in ("some_total_us", "full_total_us"):
        if k in a["psi"] and k in b["psi"]:
            d["psi_" + k] = b["psi"][k] - a["psi"][k]
    # Fill the v2 name from the v1 name so later code has one key to use.
    if "pgmajfault" not in d and "total_pgmajfault" in d:
        d["pgmajfault"] = d["total_pgmajfault"]
    return d
