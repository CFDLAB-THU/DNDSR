"""Review aggregate value crossings in selected DNDSR CUDA translation units."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
SCOPE = ("Advisory AST inventory. Recognized shared-memory staging, cp.async and standalone "
         "vector loads are excluded. Only PTX/SASS can confirm thread-local stores.")
FIELDS = ("priority", "kind", "max_bytes", "min_bytes", "location", "function", "target",
          "source", "type", "origin", "form", "use", "in_loop", "grid_constant",
          "address_use", "callee", "declaration", "entry_count", "units")


def short(text):
    return text.replace(str(ROOT) + "/", "")


def remap_nodiscard(temporary):
    """Clang rejects [[nodiscard]] between a CUDA attribute and a declaration.

    Reorder on a temporary copy. Keep locations relative to the original files.
    """
    args, paths = [], []
    pattern = re.compile(rb"\b(DNDS_(?:DEVICE_CALLABLE|DEVICE|HOST)|__device__|__host__)"
                         rb"([ \t]+)(\[\[nodiscard\]\])")
    for path in sorted((ROOT / "src").rglob("*.hpp")):
        contents = path.read_bytes()
        adjusted = pattern.sub(rb"\3\2\1", contents)
        if adjusted != contents:
            shadow = temporary / str(len(paths))
            shadow.write_bytes(adjusted)
            args.extend(["-Xclang", "-remap-file", "-Xclang", f"{path};{shadow}"])
            paths.append(short(str(path)))
    return args, paths


def remap_guards(temporary, libstdcxx_header):
    """Give two host-only error declarations device visibility in Clang's AST.

    These declarations have no implementation here. Preserve the expressions
    and types at callers, including the original std::array::at arguments.
    """
    mappings = [
        (ROOT / "src/DNDS/Core/Errors.hpp", "[[noreturn]] void assert_false(",
         "[[noreturn]] __attribute__((host,device)) void assert_false("),
        (libstdcxx_header, "  void\n  __throw_out_of_range_fmt(",
         "  __attribute__((host,device)) void\n  __throw_out_of_range_fmt("),
    ]
    flags, files = ["-Xclang", "-fcuda-allow-variadic-functions"], []
    for path, original, annotated in mappings:
        content = path.read_text()
        if content.count(original) != 1:
            raise ValueError(f"unsupported guard declaration in {path}")
        dest = temporary / f"guard-{len(files)}"
        dest.write_text(content.replace(original, annotated))
        flags.extend(["-Xclang", "-remap-file", "-Xclang", f"{path};{dest}"])
        files.append(short(str(path)))
    return flags, files


def options(command, cuda_path, resource_dir, arch):
    """Project a CMake NVCC command onto the Clang CUDA frontend."""
    argv = command.get("arguments") or shlex.split(command["command"])
    flags = ["-x", "cuda", "--cuda-device-only", f"--cuda-path={cuda_path}",
             f"--cuda-gpu-arch={arch}", f"-resource-dir={resource_dir}", "-fsyntax-only",
             "-fno-modules", "-Wno-unknown-cuda-version", "-Wno-deprecated-declarations"]
    if "-rdc=true" in argv or "--relocatable-device-code=true" in argv:
        flags.append("-fgpu-rdc")
    nvcc = next((Path(arg) for arg in argv if Path(arg).name == "nvcc"), None)
    if nvcc is None or not nvcc.is_absolute():
        raise ValueError("expected a CMake command with an absolute path to nvcc")
    toolkit = str(nvcc.parent.parent) + "/"
    tail = iter(argv[1:])
    for arg in tail:
        if arg in ("-I", "-D", "-U", "-isystem", "-include", "-iquote"):
            flags.append(arg)
            arg = next(tail)
        elif not arg.startswith(("-I", "-D", "-U", "-isystem", "-std=", "-iquote")):
            continue
        flags.append(arg.replace(toolkit, f"{cuda_path}/"))
    return flags


def select(database, name):
    candidates = []
    for item in database:
        path = (Path(item["directory"]) / item["file"]).resolve()
        if path.suffix == ".cu" and (path == Path(name).resolve() or str(path).endswith("/" + name)):
            candidates.append((path, item))
    if len(candidates) != 1:
        raise ValueError(f"{name} matched {len(candidates)} CUDA compile commands, expected one")
    return candidates[0]


def priority(row, threshold):
    if row["max_bytes"] < threshold:
        return "inventory"
    if row["kind"] == "kernel-parameter":
        if row["grid_constant"] or not row["address_use"]:
            return "inventory"
        return "parameter-address"
    if row["form"] in ("nrvo", "prvalue"):
        return "construction"
    if row["use"] == "modified":
        return "mutable"
    if row["max_bytes"] >= 256:
        return "large"
    return "review"


def parameter_list(review, output):
    """One review decision per formal parameter, with every existing-object call site."""
    groups = {}
    for row in review:
        if row["kind"] != "argument" or row["form"] not in ("lvalue", "xvalue"):
            continue
        key = row["declaration"], row["target"]
        groups.setdefault(key, []).append(row)
    columns = ["declaration", "target", "callee", "max_bytes", "min_bytes", "uses", "calls", "locations"]
    with (output / "parameters.csv").open("x", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        for key, items in groups.items():
            locations = sorted({item["location"] for item in items})
            uses = sorted({item["use"] for item in items})
            callees = sorted({item["callee"] for item in items})
            writer.writerow([*key, " | ".join(callees), max(int(i["max_bytes"]) for i in items),
                             min(int(i["min_bytes"]) for i in items), " ".join(uses),
                             len(locations), " ".join(locations)])


def reduce_inventory(units, output, threshold):
    # A header specialization may be instantiated under several entry points
    # and in more than one translation unit. Preserve raw records separately.
    groups = {}
    for unit, records in units:
        entries = {r["id"]: (r["location"], r["function"], r["signature"])
                   for r in records if r["kind"] == "entry"}
        for row in records:
            if "bytes" not in row:
                continue
            key = tuple(row.get(k) for k in ("location", "kind", "function", "target",
                                            "callee", "declaration", "form", "origin",
                                            "use", "in_loop", "grid_constant", "address_use"))
            if key not in groups:
                groups[key] = dict(row, min_bytes=row["bytes"], max_bytes=0, kernels=set(), units=set())
            group = groups[key]
            group["min_bytes"] = min(group["min_bytes"], row["bytes"])
            if group["max_bytes"] < row["bytes"]:
                group["max_bytes"] = row["bytes"]
                group["type"] = row["type"]
            group["kernels"].update(entries[i] for i in row["entries"])
            group["units"].add(unit)
    rows = []
    for group in groups.values():
        group["priority"] = priority(group, threshold)
        group["entry_count"] = len(group["kernels"])
        group["units"] = " ".join(sorted(group["units"]))
        rows.append({k: short(str(group.get(k, ""))).replace("\n", " ") for k in FIELDS})
    order = ["large", "review", "parameter-address", "mutable", "construction", "inventory"]
    rows.sort(key=lambda r: (order.index(r["priority"]), -int(r["max_bytes"]), r["location"], r["kind"]))
    review = [r for r in rows if r["priority"] != "inventory"]
    for filename, items in (("inventory.csv", rows), ("review.csv", review)):
        with (output / filename).open("x", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(items)
    parameter_list(review, output)
    return len(rows), len(review)


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=SCOPE)
    parser.add_argument("--checker", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True, help="NVCC CMake build with compile_commands.json")
    parser.add_argument("--output", type=Path, required=True, help="New directory outside the source tree")
    parser.add_argument("--clang", default="clang++-19", help="Must match the checker LLVM version")
    parser.add_argument("--arch", default="sm_80")
    parser.add_argument("--cuda-path", type=Path, required=True)
    parser.add_argument("--clang19-compat", action="store_true",
                        help="Reorder nodiscard on read-only overlays and disable DNDS device assertions for analysis")
    parser.add_argument("--libstdcxx-guards", type=Path, metavar="FUNCTEXCEPT_HEADER",
                        help="For Clang 19 only, model two host-only error guards as device callable")
    parser.add_argument("--review-bytes", type=int, default=64)
    parser.add_argument("sources", nargs="+", help="Paths or unique .cu suffixes")
    args = parser.parse_args()
    if args.libstdcxx_guards and not args.clang19_compat:
        parser.error("--libstdcxx-guards requires --clang19-compat")
    db_file = args.build.resolve() / "compile_commands.json"
    db = json.loads(db_file.read_text())
    commands = [select(db, name) for name in args.sources]
    resource = subprocess.check_output([args.clang, "-print-resource-dir"], text=True).strip()
    checker = args.checker.resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    print(SCOPE, flush=True)
    report = dict(scope=SCOPE, checker=str(checker), compile_commands=str(db_file),
                  clang=subprocess.check_output([args.clang, "--version"], text=True).splitlines()[0],
                  review_bytes=args.review_bytes, clang19_compat=args.clang19_compat,
                  remapped_headers=[], units=[])
    successful = []
    with tempfile.TemporaryDirectory(prefix="cuda-copy-") as temporary:
        compat = []
        if args.clang19_compat:
            compat, report["remapped_headers"] = remap_nodiscard(Path(temporary))
            print("Clang 19 diagnostic mode. CUDA headers from", args.cuda_path,
                  "with DNDS_NDEBUG_DEVICE and temporary nodiscard remaps.", flush=True)
        if args.libstdcxx_guards:
            guards, files = remap_guards(Path(temporary), args.libstdcxx_guards.resolve(strict=True))
            report["guard_declarations"] = files
            compat.extend(guards)
            print("Diagnostic declarations only. assert_false and __throw_out_of_range_fmt are modeled "
                  "as device callable and variadic device declarations are allowed.", flush=True)
        for i, (path, command) in enumerate(commands):
            unit = f"{i:03d}-{path.stem}"
            flags = options(command, args.cuda_path.resolve(), resource, args.arch)
            if args.clang19_compat:
                flags += ["-DDNDS_NDEBUG_DEVICE", "-Wno-unknown-attributes", "-Wno-ignored-attributes"]
            cmd = [str(checker), f"--source-root={ROOT}/src", f"--source-root={db_file.parent}/src",
                   str(path), "--", *flags]
            with (output / (unit + ".log")).open("x") as diagnostics:
                result = subprocess.run(cmd + compat, cwd=command["directory"], text=True,
                                        stdout=subprocess.PIPE, stderr=diagnostics)
            records = [json.loads(line) for line in result.stdout.splitlines()] if not result.returncode else []
            coverage = [r for r in records if r["kind"] == "coverage"]
            ok = len(coverage) == 1 and coverage[0]["entries"] > 0
            summary = dict(name=unit, source=short(str(path)), exit=result.returncode, accepted=ok,
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest(), command=cmd,
                           directory=command["directory"])
            if ok:
                summary.update(coverage[0])
                (output / (unit + ".jsonl")).write_text(result.stdout)
                successful.append((unit, records))
                print(f"{unit}  {summary['entries']} entries, {summary['functions']} reachable functions", flush=True)
            else:
                print(f"{unit}  CHECK FAILED or no CUDA entries. See {unit}.log", flush=True)
            report["units"].append(summary)
    count, review = reduce_inventory(successful, output, args.review_bytes)
    report.update(inventory=count, review=review)
    (output / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{review} review rows from {count} grouped observations in {output}")
    return 0 if len(successful) == len(commands) else 2


if __name__ == "__main__":
    raise SystemExit(main())
