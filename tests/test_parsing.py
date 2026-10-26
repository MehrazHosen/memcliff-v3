"""Unit tests for the parts that do not need Docker. Run: python3 -m unittest discover tests"""

import json
import os
import tempfile
import unittest

from memcliff import bench, cgroup, pagecache

V2_STAT = """anon 104857600
file 734003200
file_mapped 700000000
pgfault 5000
pgmajfault 1200
workingset_refault_file 900
workingset_refault_anon 0
"""

V2_PRESSURE = """some avg10=1.50 avg60=0.40 avg300=0.10 total=2500000
full avg10=1.00 avg60=0.20 avg300=0.05 total=1500000
"""

V2_IO = """259:0 rbytes=1048576 wbytes=4096 rios=10 wios=1 dbytes=0 dios=0
8:0 rbytes=2097152 wbytes=0 rios=5 wios=0 dbytes=0 dios=0
"""

V1_BLKIO = """8:0 Read 3000
8:0 Write 100
8:0 Sync 3100
8:0 Async 0
8:0 Total 3100
Total 3100
"""


def snap(t, rbytes, majf, refault, some, full):
    return {"t": t, "io": {"rbytes": rbytes, "wbytes": 0, "rios": 0, "wios": 0},
            "stat": {"pgmajfault": majf, "workingset_refault_file": refault},
            "psi": {"some_total_us": some, "full_total_us": full}}


class ParserTests(unittest.TestCase):
    def test_flat_keyed(self):
        s = cgroup.parse_flat_keyed(V2_STAT)
        self.assertEqual(s["pgmajfault"], 1200)
        self.assertEqual(s["file"], 734003200)

    def test_pressure(self):
        p = cgroup.parse_pressure(V2_PRESSURE)
        self.assertEqual(p, {"some_total_us": 2500000, "full_total_us": 1500000})

    def test_io_v2_sums_devices(self):
        io = cgroup.parse_io_stat_v2(V2_IO)
        self.assertEqual(io["rbytes"], 3145728)
        self.assertEqual(io["rios"], 15)

    def test_blkio_v1(self):
        io = cgroup.parse_blkio_v1(V1_BLKIO)
        self.assertEqual(io["rbytes"], 3000)
        self.assertEqual(io["wbytes"], 100)

    def test_proc_cgroup(self):
        v2 = "0::/system.slice/docker-abc.scope\n"
        self.assertEqual(cgroup.parse_proc_cgroup(v2, 2), "/system.slice/docker-abc.scope")
        v1 = "12:pids:/docker/abc\n4:memory:/docker/abc\n0::/\n"
        self.assertEqual(cgroup.parse_proc_cgroup(v1, 1), "/docker/abc")

    def test_delta(self):
        d = cgroup.delta(snap(0, 100, 1, 1, 0, 0), snap(2, 600, 11, 6, 500000, 100000))
        self.assertEqual(d["rbytes"], 500)
        self.assertEqual(d["pgmajfault"], 10)
        self.assertEqual(d["psi_some_total_us"], 500000)
        self.assertAlmostEqual(d["duration_s"], 2)


class PhaseTests(unittest.TestCase):
    def test_phases_from_progress_markers(self):
        s0 = snap(0, 0, 0, 0, 0, 0)
        markers = [
            {"what": "starting", "snap": snap(0.1, 0, 0, 0, 0, 0)},
            {"what": "warmup prompt run", "snap": snap(2, 1000, 10, 0, 0, 0)},       # load ends
            {"what": "prompt run 1/3", "snap": snap(3, 1500, 15, 0, 0, 0)},
            {"what": "prompt run 2/3", "snap": snap(4, 2000, 20, 0, 0, 0)},
            {"what": "prompt run 3/3", "snap": snap(5, 2500, 25, 0, 0, 0)},
            {"what": "starting", "snap": snap(6, 3000, 30, 0, 0, 0)},                # pp ends
            {"what": "warmup generation run", "snap": snap(6.1, 3000, 30, 0, 0, 0)},
            {"what": "generation run 1/3", "snap": snap(7, 4000, 40, 5, 0, 0)},       # tg starts
            {"what": "generation run 2/3", "snap": snap(9, 6000, 60, 10, 0, 0)},
            {"what": "generation run 3/3", "snap": snap(11, 8000, 80, 15, 0, 0)},
        ]
        s_end = snap(13, 10000, 100, 20, 3000000, 1000000)
        ph = bench.derive_phases(s0, markers, s_end, n_prompt=64, n_gen=32, reps=3)
        self.assertEqual(ph["load"]["rbytes"], 1000)
        self.assertEqual(ph["pp"]["rbytes"], 1500)       # 1500 -> 3000
        self.assertEqual(ph["pp"]["tokens"], 192)
        self.assertEqual(ph["tg"]["rbytes"], 6000)       # 4000 -> 10000
        self.assertEqual(ph["tg"]["tokens"], 96)
        self.assertAlmostEqual(bench.per_token(ph["tg"], "rbytes"), 62.5)

    def test_bench_output(self):
        lines = [json.dumps({"n_prompt": 64, "n_gen": 0, "avg_ts": 50.0}) + "\n",
                 "not json\n",
                 json.dumps({"n_prompt": 0, "n_gen": 32, "avg_ts": 7.5, "samples_ts": [7, 8]}) + "\n"]
        results, pp, tg = bench.parse_bench_output(lines)
        self.assertEqual(len(results), 2)
        self.assertEqual(pp["avg_ts"], 50.0)
        self.assertEqual(tg["avg_ts"], 7.5)


class DockerArgsTests(unittest.TestCase):
    def test_no_swap_sets_memory_swap_equal(self):
        a = bench.build_run_args("n", "img", "/m", 1024, False, 4096, "0-3")
        self.assertEqual(a[a.index("--memory-swap") + 1], "1024")

    def test_swap_adds_budget(self):
        a = bench.build_run_args("n", "img", "/m", 1024, True, 4096, None)
        self.assertEqual(a[a.index("--memory-swap") + 1], "5120")
        self.assertNotIn("--cpuset-cpus", a)

    def test_unlimited_has_no_memory_flags(self):
        a = bench.build_run_args("n", "img", "/m", None, False, 4096, "0")
        self.assertNotIn("--memory", a)
        self.assertNotIn("--memory-swap", a)

    def test_bench_cmd_turns_off_repack(self):
        cmd = bench.build_bench_cmd("m.gguf", {"n_prompt": 64, "n_gen": 32, "reps": 3}, "mmap", 4)
        self.assertEqual(cmd[cmd.index("--repack") + 1], "0")
        self.assertEqual(cmd[cmd.index("-lm") + 1], "mmap")


class PageCacheTests(unittest.TestCase):
    def test_evict_and_measure(self):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(os.urandom(4 * 1024 * 1024))
            path = f.name
        try:
            with open(path, "rb") as f:
                f.read()  # bring it into the cache
            before = pagecache.resident_fraction(path)
            after = pagecache.make_cold(path, "file")
            self.assertIsNotNone(before)
            self.assertGreater(before, 0.5)
            self.assertLess(after, 0.5)
        finally:
            os.unlink(path)


if __name__ == "__main__":
    unittest.main()
