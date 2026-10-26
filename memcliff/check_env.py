"""Check that this machine is ready for MemCliff experiments.

Usage (from the repo root):
    python3 -m memcliff.check_env

Prints a PASS / WARN / FAIL list and saves the details to results/env/.
"""

import json
import os
import sys
import time

from . import hostinfo

GiB = 1024 ** 3


def main():
    info = hostinfo.collect(".", "models")
    checks = []

    def add(level, what, detail):
        checks.append((level, what, detail))

    add("PASS" if sys.version_info >= (3, 8) else "FAIL", "Python 3.8+", info["python"])

    d = info["docker"]
    if d.get("ok"):
        add("PASS", "Docker access", "server %s, cgroup driver %s" % (d["server_version"], d["cgroup_driver"]))
    else:
        add("FAIL", "Docker access", "cannot talk to Docker: %s (fix: ask the admin to add you "
            "to the 'docker' group, then log out and in)" % d.get("error", "")[:120])

    if info["cgroup_version"] == 2:
        add("PASS", "cgroup v2", "full counters available (memory, I/O, pressure)")
    else:
        add("WARN", "cgroup v2", "this machine uses cgroup v1: runs work, but there are no "
            "pressure (PSI) numbers and fewer counters")

    mem = info["mem_total_bytes"] or 0
    if mem >= 7.5 * GiB:
        add("PASS", "RAM", "%.1f GiB" % (mem / GiB))
    elif mem >= 4 * GiB:
        add("WARN", "RAM", "%.1f GiB: use the small model (qwen3-1.7b-q8_0)" % (mem / GiB))
    else:
        add("FAIL", "RAM", "%.1f GiB: at least 4 GiB is needed" % (mem / GiB))

    cpus = info["cpus_available"]
    add("PASS" if cpus >= 4 else "WARN", "CPUs", "%d available%s" % (
        cpus, "" if cpus >= 4 else ": works, but results will be slower and noisier than with 4"))

    free = info["disk_free_bytes"]
    add("PASS" if free >= 15 * GiB else ("WARN" if free >= 8 * GiB else "FAIL"), "Free disk",
        "%.1f GiB (models + image need about 6-8 GiB)" % (free / GiB))

    swap = info["swap_total_bytes"] or 0
    if swap >= 4 * GiB:
        add("PASS", "Swap", "%.1f GiB" % (swap / GiB))
    else:
        add("WARN", "Swap", "%.1f GiB: the 'anon-swap' mode needs swap (4+ GiB). The other modes "
            "still run. To add swap you need sudo, see README." % (swap / GiB))

    add("PASS" if info["sudo_without_password"] else "INFO", "sudo",
        "passwordless sudo works" if info["sudo_without_password"]
        else "no passwordless sudo (fine: only needed to add swap)")

    rot = info["model_disk_rotational"]
    add("INFO", "Model disk", "%s (%s), read_ahead_kb=%s" % (
        info["model_disk"], {0: "SSD", 1: "spinning disk"}.get(rot, "type unknown"), info["read_ahead_kb"]))
    add("INFO", "Kernel", "%s, THP: %s, MGLRU: %s, swappiness: %s" % (
        info["kernel"], info["thp_enabled"], info["mglru_enabled"], info["vm_swappiness"]))

    width = max(len(c[1]) for c in checks)
    print("\nMemCliff environment check on %s\n" % info["hostname"])
    for level, what, detail in checks:
        print("  [%-4s] %-*s  %s" % (level, width, what, detail))

    os.makedirs("results/env", exist_ok=True)
    path = "results/env/env-%s-%s.json" % (info["hostname"], time.strftime("%Y%m%d-%H%M%S"))
    with open(path, "w") as f:
        json.dump({"info": info, "checks": checks}, f, indent=2)
    print("\nSaved details to %s" % path)

    fails = [c for c in checks if c[0] == "FAIL"]
    if fails:
        print("\nFix the FAIL items before running experiments.")
        return 1
    print("\nReady. Next: build the image (see README step 2).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
