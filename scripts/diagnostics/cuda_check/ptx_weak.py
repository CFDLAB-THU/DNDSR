#!/usr/bin/env python3
"""Compare initialized weak byte arrays in each binary's embedded relocatable PTX."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import re
import subprocess
import sys


ARRAY = re.compile(
    rb"^\.weak\s+\.(?:global|const)\s+(?:\.align\s+\d+\s+)?\.b8\s+"
    rb"([^\s\[]+)\s*\[(\d+)\]\s*=\s*\{([^}]*)\}\s*;"
)


def declarations(lines):
    """Stream cuobjdump output, including PTX images without an identifier."""
    lines = iter(lines)
    arch = unit = None
    image = 0
    for line in lines:
        if line.startswith(b"Fatbin "):
            arch = unit = None
            if line.startswith(b"Fatbin ptx "):
                image += 1
                unit = f"ptx#{image}"
        elif line.startswith(b"arch = "):
            arch = line.split()[-1].decode()
        elif line.startswith(b"identifier = "):
            unit = Path(line.partition(b"= ")[2].strip().decode()).name or unit
        elif line.lstrip().startswith(b".weak"):
            line = line.lstrip()
            if b".b8" not in line or not re.match(rb"\.weak\s+\.(?:global|const)\s", line):
                continue
            # A long NVCC byte initializer can wrap across multiple lines.
            if b";" not in line:
                parts = [line]
                for part in lines:
                    parts.append(part)
                    if b";" in part:
                        break
                line = b"".join(parts)
            if b"=" not in line or b"[" not in line:
                continue
            if not arch or not unit:
                raise ValueError("PTX array outside a named architecture or input image")
            yield arch, unit, ARRAY.match(line)


def inventory(lines):
    values = defaultdict(lambda: defaultdict(set))
    units = set()
    skipped = 0
    for arch, unit, decl in declarations(lines):
        units.add((arch, unit))
        if not decl:
            skipped += 1
            continue
        size = int(decl[2])
        tokens = decl[3].strip().rstrip(b",")
        try:
            data = bytes(int(token, 0) for token in tokens.split(b",")) if tokens else b""
        except ValueError:
            skipped += 1  # e.g. relocation expressions
            continue
        if len(data) > size:
            raise ValueError("initializer exceeds declared byte count")
        # Preserve the extent and compare implicit and explicit zero tails equally.
        values[arch, decl[1].decode()][size, data.rstrip(b"\0")].add(unit)
    return values, len(units), skipped


def inspect(path, cuobjdump):
    with subprocess.Popen([cuobjdump, "--all-fatbin", "--dump-ptx", path],
                          stdout=subprocess.PIPE) as dump:
        try:
            result = inventory(dump.stdout)
        finally:
            dump.stdout.close()
        if dump.wait():
            raise RuntimeError(f"cuobjdump failed for {path}")
    if not result[0]:
        raise ValueError(f"{path} has no readable initialized weak PTX byte arrays")
    return result


def possible_families(values):
    """Different literals in one function under different suffixes are advisory."""
    groups = defaultdict(lambda: defaultdict(set))
    for (arch, name), payloads in values.items():
        base, _, suffix = name.rpartition("$")
        if base and suffix.isdigit():
            for data, units in payloads.items():
                groups[arch, base][data].update(units)
    for (arch, base), payloads in sorted(groups.items()):
        sources = set().union(*payloads.values())
        if len(sources) > 1 and len(payloads) > 1:
            yield arch, base, len(payloads), len(sources)


def run(args):
    artifacts = {}
    for item in args.artifacts:
        label, sep, path = item.partition("=")
        if not sep:
            label, path = Path(item).name, item
        if not label or label in artifacts or not Path(path).is_file():
            raise ValueError(f"expected a unique label and an existing binary, got {item!r}")
        artifacts[label] = Path(path).resolve()
    args.out.mkdir(parents=True)
    conflicts_found = skipped_total = 0
    with ((args.out / "conflicts.csv").open("x", newline="") as report,
          (args.out / "summary.csv").open("x", newline="") as summary,
          (args.out / "families.csv").open("x", newline="") as review):
        conflicts, counts, families = (csv.writer(f, lineterminator="\n")
                                      for f in (report, summary, review))
        conflicts.writerow(["label", "arch", "name", "value_hex", "units"])
        counts.writerow(["label", "units_with_arrays", "names", "skipped", "conflicts"])
        families.writerow(["label", "arch", "family", "values", "units"])
        for label, path in artifacts.items():
            values, units, skipped = inspect(path, args.cuobjdump)
            families.writerows([label, *row] for row in possible_families(values))
            hits = 0
            for (arch, name), payloads in sorted(values.items()):
                if len(payloads) < 2:
                    continue
                hits += 1
                for (size, data), sources in sorted(payloads.items()):
                    conflicts.writerow([label, arch, name, data.ljust(size, b"\0").hex(),
                                        " ".join(sorted(sources))])
            counts.writerow([label, units, len(values), skipped, hits])
            print(f"{label}  {units} units with arrays, {len(values)} names, "
                  f"{skipped} skipped, {hits} conflicts", flush=True)
            conflicts_found += hits
            skipped_total += skipped
    if skipped_total and not args.allow_skipped:
        raise ValueError("incomplete scan, inspect skipped counts before using --allow-skipped")
    return int(bool(conflicts_found) and not args.observe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", nargs="+", required=True, metavar="[LABEL=]BINARY")
    parser.add_argument("--out", type=Path, required=True, help="new report directory")
    parser.add_argument("--cuobjdump", default="cuobjdump")
    parser.add_argument("--observe", action="store_true", help="record conflicts without failing")
    parser.add_argument("--allow-skipped", action="store_true",
                        help="permit partial coverage of initialized byte arrays")
    try:
        return run(parser.parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"PTX scan failed — {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
