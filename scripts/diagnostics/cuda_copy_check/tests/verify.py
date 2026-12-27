"""Check exact advisory sites without the CUDA SDK, nvcc, a GPU or solver libraries."""
from collections import Counter
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile

CHECKER = Path(sys.argv[1]).resolve()
SOURCE = Path(__file__).with_name("values.cu").resolve()
FLAGS = ["-x", "cuda", "--cuda-device-only", "--cuda-gpu-arch=sm_80",
         "-nocudalib", "-nocudainc", "-std=c++17", "-Wno-unknown-cuda-version"]


def check(*flags):
    output = subprocess.check_output([CHECKER, *flags, SOURCE, "--", *FLAGS], text=True)
    return [json.loads(line) for line in output.splitlines()]


def main():
    labels = {i: line.split("//", 1)[1].strip()
              for i, line in enumerate(SOURCE.read_text().splitlines(), 1) if "//" in line}
    records = check()
    observations = [r for r in records if "bytes" in r]
    grouped = {}
    for row in observations:
        label = labels.get(int(row["location"].rsplit(":", 2)[1]), row["location"])
        grouped.setdefault(label, []).append(row)
        assert row["bytes"] == 128, row

    expected = {
        "parameters": ["kernel-parameter", "kernel-parameter"],
        "alternate-parameter": ["kernel-parameter"],
        "base-member": ["base", "member"],
        "field": ["field"],
        "return-copy": ["return"],
        "return-named": ["return"],
        "return-fresh": ["return"],
        "argument": ["argument"],
        "changed-argument": ["argument"],
        "temporary-argument": ["argument"],
        "repeated": ["argument"],
        "alternate": ["argument"],
        "enabled-only": ["argument"],
        "local": ["local"],
        "lost-reference": ["local"],
        "mutable": ["local"],
        "capture": ["capture"],
        "assignment": ["assignment"],
        "private": ["local"],
    }
    actual = {key: Counter(r["kind"] for r in rows) for key, rows in grouped.items()}
    wanted = {key: Counter(kinds) for key, kinds in expected.items()}
    assert actual == wanted, (actual, wanted)
    assert grouped["return-copy"][0]["form"] == "lvalue"
    assert grouped["return-fresh"][0]["form"] == "prvalue"
    assert grouped["return-named"][0]["form"] == "nrvo"
    assert grouped["lost-reference"][0]["origin"] == "borrowed-result"
    assert grouped["argument"][0]["use"] == "indirect-write"
    assert grouped["argument"][0]["callee"] == "Consume"
    declaration = grouped["argument"][0]["declaration"]
    assert labels[int(declaration.rsplit(":", 2)[1])] == "consume-declaration"
    assert grouped["temporary-argument"][0]["form"] == "prvalue"
    assert grouped["changed-argument"][0]["use"] == "modified"
    assert grouped["mutable"][0]["use"] == "modified"
    assert grouped["repeated"][0]["in_loop"]
    assert grouped["enabled-only"][0]["entries"] == grouped["argument"][0]["entries"]
    assert grouped["alternate"][0]["entries"] != grouped["argument"][0]["entries"]
    assert grouped["private"][0]["origin"] == "indirect"
    params = {r["target"]: r for r in grouped["parameters"]}
    assert params["input"]["grid_constant"] and not params["other"]["grid_constant"]
    assert params["other"]["address_use"]

    summary = records[-1]
    assert summary["kind"] == "coverage" and summary["entries"] == 3, summary
    assert summary["shared_writes_excluded"] == 4, summary
    assert summary["async_staging_excluded"] == 2, summary
    assert summary["vector_loads_excluded"] == 1, summary
    assert not any("bytes" in r for r in check("--min-bytes=129"))

    with tempfile.TemporaryDirectory() as temp:
        # A header reachable from the same entry in two translation units
        # should aggregate to one site while preserving each raw record.
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(SOURCE.parents[1]))
        import scan

        out = Path(temp)
        scan.reduce_inventory([("first", records), ("second", records)], out, 64)
        with (out / "review.csv").open() as f:
            review = list(csv.DictReader(f))
        assert len(review) == len(observations) - 1  # grid-constant input
        assert all(r["entry_count"] == "1" and r["units"] == "first second" for r in review)
        assert all(r["grid_constant"] != "True" for r in review)
        assert Counter(r["priority"] for r in review)["construction"] == 3
        with (out / "parameters.csv").open() as f:
            parameters = {r["callee"]: int(r["calls"]) for r in csv.DictReader(f)}
        assert parameters == {"Consume": 4, "Change": 1}, parameters
        with (out / "inventory.csv").open() as f:
            assert len(list(csv.DictReader(f))) == len(observations)

        src = Path(temp) / "invalid.cu"
        src.write_text("__attribute__((global)) void F() { broken(); }\n")
        result = subprocess.run([CHECKER, src, "--", *FLAGS], text=True, capture_output=True)
        assert result.returncode and not result.stdout, result


if __name__ == "__main__":
    main()
