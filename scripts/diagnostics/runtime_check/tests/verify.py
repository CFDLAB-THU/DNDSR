"""Use the actual Runtime headers and compare rule IDs at exact source lines."""
import collections
from pathlib import Path
import re
import subprocess
import sys

here = Path(__file__).resolve().parent
case = here / "contracts.cpp"
expected = collections.Counter(
    (i, m[1]) for i, line in enumerate(case.read_text().splitlines(), 1)
    if (m := re.search(r"// expect ([a-z-]+)", line)))
if not expected:
    raise SystemExit("No expected Runtime diagnostics")

command = [sys.argv[1], "--fail-on-findings", str(case), "--", "-std=c++17",
           "-I" + str(here.parents[3] / "src"), "-fno-color-diagnostics"]
run = subprocess.run(command, capture_output=True, text=True, timeout=90)
found = collections.Counter(
    (int(line), rule) for line, rule in re.findall(
        r"contracts\.cpp:(\d+):\d+: warning: .*?\[dnds-([a-z-]+)\]", run.stderr))
if run.returncode != 1 or expected != found or run.stderr.count("[dnds-") != sum(found.values()):
    print(run.stderr, file=sys.stderr)
    raise SystemExit(
        f"Exit {run.returncode}. Missing {expected - found}. Unexpected {found - expected}.")
print(
    f"Matched {sum(found.values())} diagnostics on exact lines. All other sites clean.")
