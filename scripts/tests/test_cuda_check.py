"""Offline contracts for the optional CUDA diagnostics. No toolkit or GPU required."""
from argparse import Namespace
import csv
import importlib.util
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch


def module(name):
    path = Path(__file__).resolve().parents[1] / "diagnostics" / "cuda_check" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


weak = module("ptx_weak")
san = module("sanitizer")
CLEAN = "========= ERROR SUMMARY: 0 errors\n"
FIRST = b"""Fatbin ptx code:
arch = sm_80
identifier = a.cu
.weak .global .align 8 .b8 foo$1[4] = {1, 0, 0, 0};
.weak .global .align 8 .b8 uninitialized[16];
"""
SECOND = b"""Fatbin ptx code:
arch = sm_80
identifier = b.cu
.weak .const .align 4 .b8 foo$1[4] = {0x01,
0};
.weak .global .b8 foo$2[4] = {2};
"""


class WeakDataTest(unittest.TestCase):
    def test_equivalent_literals_and_advisory_family(self):
        values, units, skipped = weak.inventory((FIRST + SECOND).splitlines())
        self.assertEqual((units, skipped), (2, 0))
        self.assertEqual(values["sm_80", "foo$1"], {(4, b"\1"): {"a.cu", "b.cu"}})
        self.assertEqual(list(weak.possible_families(values)), [("sm_80", "foo", 2, 2)])

    def test_separate_architectures_and_unnamed_images(self):
        other = SECOND.replace(b"sm_80", b"sm_90").replace(b"identifier = b.cu\n", b"")
        values, units, _ = weak.inventory((FIRST + other).splitlines())
        self.assertEqual(units, 2)
        self.assertEqual(len(values), 3)
        self.assertEqual(values["sm_90", "foo$1"], {(4, b"\1"): {"ptx#2"}})

    def test_length_collision_and_relocation(self):
        other = SECOND.replace(b"foo$1[4]", b"foo$1[3]").replace(b"{2}", b"{generic(ref)}")
        values, _, skipped = weak.inventory((FIRST + other).splitlines())
        self.assertEqual(len(values["sm_80", "foo$1"]), 2)
        self.assertEqual(skipped, 1)
        with self.assertRaisesRegex(ValueError, "exceeds"):
            weak.inventory(FIRST.replace(b"foo$1[4]", b"foo$1[2]").splitlines())

    def test_conflict_exit_and_preserved_receipt(self):
        inventory = weak.inventory((FIRST + SECOND.replace(b"0x01", b"0x02")).splitlines())
        with tempfile.TemporaryDirectory() as tmp, patch.object(weak, "inspect", return_value=inventory):
            args = Namespace(artifacts=[f"test={__file__}"], out=Path(tmp) / "report",
                             cuobjdump="unused", observe=False, allow_skipped=False)
            self.assertEqual(weak.run(args), 1)
            with (args.out / "conflicts.csv").open() as report:
                rows = list(csv.DictReader(report))
            self.assertEqual([row["value_hex"] for row in rows], ["01000000", "02000000"])
            with self.assertRaises(FileExistsError):
                weak.run(args)
            args.out = Path(tmp) / "observation"
            args.observe = True
            self.assertEqual(weak.run(args), 0)


class SanitizerTest(unittest.TestCase):
    def test_summary_and_warnings(self):
        self.assertFalse(san.check_summary("memcheck", CLEAN))
        self.assertFalse(san.check_summary("synccheck", CLEAN + CLEAN))
        self.assertTrue(san.check_summary("initcheck", ""))
        self.assertTrue(san.check_summary("memcheck", "No kernels were launched\n" + CLEAN))
        self.assertTrue(san.check_summary("memcheck", "ERROR SUMMARY: 1 error\n" + CLEAN))
        race = "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
        self.assertFalse(san.check_summary("racecheck", race))
        self.assertTrue(san.check_summary("racecheck", race.replace("0 warnings", "1 warning")))
        self.assertTrue(san.check_summary("racecheck", CLEAN))

    def test_mangled_launch_count_uses_literal_substrings(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "launches.sqlite"
            db = sqlite3.connect(path)
            db.executescript("""
                CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(mangledName INTEGER);
                CREATE TABLE StringIds(id INTEGER, value TEXT);
                INSERT INTO StringIds VALUES (1, 'a_x'), (2, 'axx'), (3, 'unused');
                INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (1), (1), (2);
            """)
            db.close()
            self.assertEqual(san.launch_count(path, "a_x"), 2)
            self.assertEqual(san.launch_count(path, "unused"), 0)

    def test_unmatched_filter_cannot_run_sanitizer(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(san, "execute") as execute, \
                patch.object(san, "launch_count", return_value=0):
            args = Namespace(out=Path(tmp) / "run", nsys="nsys", build=None, mpi_preload=None,
                             kernel="missing", command=["test"], tool=["memcheck"])
            with self.assertRaisesRegex(RuntimeError, "no matching"):
                san.run(args)
            execute.assert_called_once()

    def test_doctest_filters_cannot_succeed_with_zero_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "no passing"):
                san.execute(["echo", "[doctest] test cases: 0 | 0 passed\n[doctest] Status: SUCCESS!"],
                            tmp, {}, Path(tmp) / "empty.log", True)


if __name__ == "__main__":
    unittest.main()
