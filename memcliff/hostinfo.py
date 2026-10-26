"""Collect facts about the machine that can change the results.

Used by check_env (to tell you what is missing) and by the sweep (to save the
setup next to the results, so every number can be traced back).
"""

import os
import platform
import shutil
import socket
import subprocess

from .cgroup import cgroup_version


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _run(cmd, timeout=20):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=timeout)
        return p.returncode, p.stdout.strip(), p.stderr.strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, "", str(e)


def meminfo():
    out = {}
    text = _read("/proc/meminfo") or ""
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1].isdigit():
            out[parts[0].rstrip(":")] = int(parts[1]) * 1024
    return out


def swap_devices():
    rows = []
    text = _read("/proc/swaps") or ""
    for line in text.splitlines()[1:]:
        parts = line.split()
        if len(parts) >= 3:
            rows.append({"name": parts[0], "type": parts[1], "size_bytes": int(parts[2]) * 1024})
    return rows


def cpu_model():
    text = _read("/proc/cpuinfo") or ""
    for line in text.splitlines():
        if line.startswith("model name"):
            return line.split(":", 1)[1].strip()
    return platform.processor() or None


def block_device_for(path):
    """Name and rotational flag (1 = spinning disk) of the device that holds path."""
    code, out, _ = _run(["df", "--output=source", path])
    if code != 0 or not out:
        return None, None
    src = out.splitlines()[-1].strip()
    if src.startswith("/dev/"):
        src = os.path.realpath(src)  # /dev/mapper/vg-lv -> /dev/dm-0
    dev = os.path.basename(src)
    # Walk up from a partition (sda1, nvme0n1p1) to its disk.
    for cand in (dev, dev.rstrip("0123456789"), dev.split("p")[0] if "nvme" in dev else dev):
        rot = _read("/sys/block/%s/queue/rotational" % cand)
        if rot is not None:
            return cand, int(rot)
    return dev, None


def docker_info():
    code, out, err = _run(["docker", "info", "--format",
                           "{{.ServerVersion}}|{{.CgroupDriver}}|{{.CgroupVersion}}|{{.Driver}}"])
    if code != 0:
        return {"ok": False, "error": (err or out)[:300]}
    parts = out.split("|")
    keys = ["server_version", "cgroup_driver", "cgroup_version", "storage_driver"]
    info = dict(zip(keys, parts))
    info["ok"] = True
    return info


def image_info(image):
    code, out, _ = _run(["docker", "image", "inspect", "-f",
                         "{{.Id}}|{{index .Config.Labels \"org.memcliff.llama_cpp_tag\"}}", image])
    if code != 0:
        return None
    img_id, tag = (out.split("|") + [""])[:2]
    code, commit, _ = _run(["docker", "run", "--rm", "--network", "none", image,
                            "cat", "/etc/llama-cpp-commit.txt"], timeout=60)
    return {"id": img_id, "llama_cpp_tag": tag, "llama_cpp_commit": commit if code == 0 else None}


def git_commit(repo_dir):
    code, out, _ = _run(["git", "-C", repo_dir, "rev-parse", "HEAD"])
    dirty_code, dirty, _ = _run(["git", "-C", repo_dir, "status", "--porcelain"])
    if code != 0:
        return None
    return out + ("-dirty" if dirty_code == 0 and dirty else "")


def collect(repo_dir=".", models_dir="models"):
    mem = meminfo()
    disk = shutil.disk_usage(repo_dir)
    dev, rot = block_device_for(models_dir if os.path.isdir(models_dir) else repo_dir)
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except AttributeError:
        cpus = list(range(os.cpu_count() or 1))
    read_ahead = _read("/sys/block/%s/queue/read_ahead_kb" % dev) if dev else None
    return {
        "hostname": socket.gethostname(),
        "os": (_read("/etc/os-release") or "").split("PRETTY_NAME=")[-1].split("\n")[0].strip('"'),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "cpu_model": cpu_model(),
        "cpus_available": len(cpus),
        "mem_total_bytes": mem.get("MemTotal"),
        "mem_available_bytes": mem.get("MemAvailable"),
        "swap_total_bytes": mem.get("SwapTotal"),
        "swap_devices": swap_devices(),
        "disk_free_bytes": disk.free,
        "model_disk": dev,
        "model_disk_rotational": rot,
        "read_ahead_kb": read_ahead,
        "cgroup_version": cgroup_version(),
        "thp_enabled": _read("/sys/kernel/mm/transparent_hugepage/enabled"),
        "mglru_enabled": _read("/sys/kernel/mm/lru_gen/enabled"),
        "vm_swappiness": _read("/proc/sys/vm/swappiness"),
        "page_cluster": _read("/proc/sys/vm/page-cluster"),
        "zswap_enabled": _read("/sys/module/zswap/parameters/enabled"),
        "docker": docker_info(),
        "sudo_without_password": _run(["sudo", "-n", "true"])[0] == 0,
        "memcliff_commit": git_commit(repo_dir),
    }
