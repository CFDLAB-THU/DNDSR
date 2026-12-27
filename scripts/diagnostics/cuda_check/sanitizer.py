#!/usr/bin/env python3
"""Run optional Compute Sanitizer checks against a CUDA build or a custom command."""

import argparse
import csv
from contextlib import closing
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory


DEFAULT_TOOLS = ("memcheck", "racecheck", "synccheck")
CARTESIAN = "dnds_test_cauchy_cartesian_rhs_cuda"
FLUX = "PerfectGasFluxCTASegments"
CASES = {
    "cartesian-flux": (CARTESIAN, "Cartesian modal CUDA RHS honors*3D", FLUX, DEFAULT_TOOLS),
    "unstructured-flux": ("dnds_test_cauchy_rhs_cuda", "CUDA integrated RHS matches generic CPU*",
                          FLUX, DEFAULT_TOOLS),
    "gradient": (CARTESIAN, "Cartesian direct P1 pairs*3D", "CompactGroupGradient", DEFAULT_TOOLS),
    "penalty": ("cfv_test_cartesian_limited_sweep_cuda", "", "ValidatePenalty", ("memcheck",)),
}


def check_summary(tool, text):
    """Return a reason on incomplete coverage or findings, including race warnings."""
    if re.search(r"no (?:kernels|attachable|CUDA)|did not launch any kernels|"
                 r"failed to (?:attach|connect|instrument)|instrumentation failed|"
                 r"terminated before first instrumented API call", text, re.I):
        return "no usable CUDA instrumentation"
    summaries = [line.strip() for line in text.splitlines() if "SUMMARY:" in line]
    clean = ("RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
             if tool == "racecheck" else "ERROR SUMMARY: 0 errors")
    if not summaries:
        return "missing Compute Sanitizer summary"
    for line in summaries:
        if line.lstrip("= ") != clean:
            return line
    return ""


def launch_count(database, kernel):
    # kns matches a substring of the mangled kernel name. Do not count a
    # symbol on disk or a host API call as a kernel that actually ran.
    with closing(sqlite3.connect(database.resolve(strict=True).as_uri() + "?mode=ro", uri=True)) as db:
        return db.execute(
            "SELECT COUNT(*) FROM CUPTI_ACTIVITY_KIND_KERNEL k "
            "JOIN StringIds s ON s.id = k.mangledName WHERE instr(s.value, ?) > 0",
            (kernel,)).fetchone()[0]


def execute(command, cwd, env, log, doctest):
    with log.open("x") as output:
        code = subprocess.run(command, env=env, cwd=cwd, stdout=output,
                              stderr=subprocess.STDOUT).returncode
    if code:
        raise RuntimeError(f"exit {code}, see {log}")
    if doctest:
        text = log.read_text(errors="replace")
        if ("[doctest] Status: SUCCESS!" not in text or
                not re.search(r"\[doctest\] test cases:\s*[1-9]\d*\s*\|", text)):
            raise RuntimeError(f"no passing doctest selection, see {log}")


def verify_filter(args, name, kernel, command, cwd, env):
    # Compute Sanitizer can report zero errors even if a filter matched nothing.
    # Profile a separate invocation. The trace is disposable, the count is kept.
    with TemporaryDirectory(dir=args.out) as tmp:
        prefix = Path(tmp) / "coverage"
        profile = [args.nsys, "profile", "--trace=cuda", "--sample=none",
                   "--cpuctxsw=none", "--export=sqlite", f"--output={prefix}"]
        execute(profile + command, cwd, env, args.out / f"{name}-coverage.log", bool(args.build))
        count = launch_count(prefix.with_suffix(".sqlite"), kernel)
    if count == 0:
        raise RuntimeError(f"no matching GPU launch for {kernel!r}")
    return count


def selections(args):
    if args.build:
        cwd = args.build.resolve(strict=True) / "test" / "cpp"
        for name in args.case or CASES:
            binary, pattern, kernel, tools = CASES[name]
            command = [str(cwd / binary)]
            if pattern:
                command.append(f"--test-case={pattern}")
            yield name, kernel, command, cwd, args.tool or tools
    else:
        yield "custom", args.kernel, args.command, Path.cwd(), args.tool or ("memcheck",)


def run(args):
    env = os.environ.copy()
    if args.build:
        env.update(OMP_NUM_THREADS="1", DNDS_DIST_OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    if args.mpi_preload:
        library = args.mpi_preload.resolve(strict=True)
        if not library.is_file() or re.search(r"[:\s]", str(library)):
            raise ValueError("expected a preload library path without spaces or colons")
        env["LD_PRELOAD"] = os.pathsep.join(filter(None, (str(library), env.get("LD_PRELOAD"))))
    args.out = args.out.resolve()
    if "%" in str(args.out):
        raise ValueError("output path cannot contain Compute Sanitizer expansion characters (%)")
    args.out.mkdir(parents=True)
    failures = 0
    with (args.out / "summary.csv").open("x", newline="") as stream:
        report = csv.writer(stream, lineterminator="\n")
        report.writerow(["case", "kernel_substring", "preflight_launches", "tool", "result", "detail"])
        for name, kernel, command, cwd, tools in selections(args):
            count = ""
            if kernel:
                count = verify_filter(args, name, kernel, command, cwd, env)
                print(f"{name}  {count} matching preflight launches", flush=True)
            for tool in tools:
                prefix = args.out / f"{name}-{tool}"
                log = prefix.with_suffix(".log")
                check = [args.sanitizer, "--tool", tool, "--error-exitcode", "4",
                         "--check-exit-code", "yes", "--log-file", str(log)]
                if kernel:
                    check.extend(["--kernel-name", f"kns={kernel}"])
                print(f"{name}  {tool}", flush=True)
                try:
                    execute(check + command, cwd, env, prefix.with_suffix(".app.log"), bool(args.build))
                    reason = check_summary(tool, log.read_text(errors="replace"))
                except RuntimeError as error:
                    reason = str(error)
                result = "FAIL" if reason else "PASS"
                report.writerow([name, kernel, count, tool, result, reason])
                stream.flush()
                if reason:
                    failures += 1
                    print(f"{name} {tool} failed — {reason}. See {log}", file=sys.stderr)
    return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new log directory")
    parser.add_argument("--build", type=Path, help="run the built-in single-rank CUDA tests")
    parser.add_argument("--case", choices=CASES, action="append", help="restrict --build, repeatable")
    parser.add_argument("--tool", choices=DEFAULT_TOOLS + ("initcheck",), action="append",
                        help="override tool selection, repeatable, each runs the command again")
    parser.add_argument("--kernel", default="", help="mangled name substring for a custom command, "
                        "runs an extra Nsight Systems preflight before sanitizing")
    parser.add_argument("--sanitizer", default="compute-sanitizer")
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("--mpi-preload", type=Path, help="optional single-process MPI startup library")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="-- executable [args...]")
    args = parser.parse_args()
    if args.command[:1] == ["--"]:
        args.command = args.command[1:]
    if bool(args.build) == bool(args.command):
        parser.error("choose either --build or a command after --")
    if (args.build and args.kernel) or (args.command and args.case):
        parser.error("--case requires --build and --kernel requires a custom command")
    if args.kernel and re.search(r"[,=\s]", args.kernel):
        parser.error("supply a single kernel name substring")
    for values in (args.case, args.tool):
        if values and len(values) != len(set(values)):
            parser.error("duplicate case or tool")
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, sqlite3.Error) as error:
        print(f"CUDA check incomplete — {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
