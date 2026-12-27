"""Enforce host pointer contracts using the CPU compile database, from the DNDSR root."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys


# Check both declarations and instantiations in the migration path. Requiring
# the named headers prevents an include change from silently losing coverage.
SETUP = ('src/Geom/Setup', 'src/Geom/Setup/PartitionRows.hpp',
         'src/Geom/Setup/PartitionOrder.hpp', 'src/Geom/Setup/EntityHaloBatch.hpp',
         'src/Geom/Setup/MeshPhases.hpp')
NATIVE = ('src/Geom', 'src/CFV', 'src/Cauchy', 'src/DNDS/Algebra', 'src/DNDS/MPI')
PRODUCTION = NATIVE + ('src/Physics', 'src/Euler', 'src/EulerP', 'src/Solver',
                       'src/DNDS/Runtime/Communication')
PREFIXES = tuple(path + '/' for path in PRODUCTION)
MIGRATION = 'src/Cauchy/Core/Domain_Migration.cpp'
HOST = ('.cpp', '.cc', '.cxx')
HEADERS = ('.h', '.hh', '.hpp', '.hxx', '.inc', '.inl', '.ipp', '.tpp')


def run(checker, database, units, scopes, containers=False, details=False):
    args = [checker, '-p', database, '--unique-sites', '--fail-on-findings']
    if containers:
        args.append('--container-only')
    if details:
        args.append('--policy-details')
    result = subprocess.run([*args, *('--scope=' + path for path in scopes), *units],
                            capture_output=True, text=True)
    lines = result.stdout.splitlines()
    summary = lines and re.fullmatch(r'SUMMARY declarations=[1-9]\d* findings=(\d+) exemptions=(\d+)', lines[-1])
    if result.returncode not in (0, 1) or not summary:
        raise ValueError(f'incomplete pointer check of {units}\n{result.stderr}\n{result.stdout}')
    records = [line for line in lines if line.startswith(('POINTER ', 'EXEMPT '))]
    findings = sum(line.startswith('POINTER ') for line in records)
    if ((findings, len(records) - findings) != (int(summary[1]), int(summary[2])) or
            bool(result.returncode) != bool(findings)):
        raise ValueError(f'inconsistent pointer checker status for {units}')
    return records


def changed_hunks(output):
    """Pair git's unquoted -z numstat paths with zero-context patch sections."""
    if not output:
        return {}
    stats, patch = output.split('\0\0', 1)
    sections = re.split(r'^diff --git ', patch, flags=re.MULTILINE)[1:]
    changed = {}
    # With --no-renames each section has one path. The human-readable
    # +++ header may be quoted, tab-terminated or repeated in a hunk.
    for stat, section in zip(stats.split('\0'), sections, strict=True):
        added, _, name = stat.split('\t', 2)
        current = set()
        for match in re.finditer(r'^@@ -[0-9,]+ \+(\d+)(?:,(\d+))? @@', section, re.MULTILINE):
            start = int(match[1])
            current.update(range(start, start + int(match[2] or 1)))
        if added != '-' and len(current) != int(added):
            raise ValueError(f'incomplete changed-line coverage for {name}')
        if current:
            changed[name] = current
    return changed


def changed_lines(base):
    """Include staged, unstaged and untracked sources in the checkout."""
    output = subprocess.check_output(['git', 'diff', '--no-color', '--no-ext-diff', '--no-textconv',
                                      '--no-renames', '--numstat', '-z', '--patch', '--unified=0',
                                      '--inter-hunk-context=0', '--relative', base, '--', 'src'], text=True)
    changed = changed_hunks(output)
    untracked = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard',
                                         '-z', '--', 'src'], text=True)
    for filename in filter(None, untracked.split('\0')):
        with Path(filename).open('rb') as stream:
            total = sum(1 for _ in stream)
            if total:
                changed[filename] = range(1, 1 + total)
    return changed


def select(line, root, changed, *, full, setup=False):
    """Preserve the ordinary report format. A type and name need not be adjacent."""
    detail = re.fullmatch(r'(.+) policy=(container|raw):(\d+):(\d+)', line)
    if not detail:
        raise ValueError(f'missing pointer policy details for {line}')
    record, kind = detail[1], detail[2]
    path, number = location(record, root)
    touched = changed.get(path, ())
    if ((setup and path.startswith(SETUP[0] + '/')) or
            (full and kind == 'container' and path.startswith(PREFIXES)) or
            number in touched or
            (touched and any(i in touched for i in range(int(detail[3]), int(detail[4]) + 1)))):
        return record
    return None


def object_file(command):
    """CMake supplies output directly on newer versions."""
    if 'output' in command:
        return command['output']
    args = command.get('arguments') or shlex.split(command['command'])
    if '-o' in args and args.index('-o') + 1 < len(args):
        return args[args.index('-o') + 1]
    return None


def ninja_targets(database, commands, root, changed):
    """Select one existing host includer per changed header. Verify each file in Clang too."""
    targets = {path: [path] for path in changed if path.endswith(HOST)}
    missing = set(targets)
    headers = {path: set() for path in changed if path.endswith(HEADERS)}
    objects = {}
    for row in commands:
        source = (Path(row['directory']) / row['file']).resolve()
        if source.suffix not in HOST or not source.is_relative_to(root / 'src'):
            continue
        unit = str(source.relative_to(root))
        missing.discard(unit)
        if headers and (output := object_file(row)):
            objects[(Path(row['directory']) / output).resolve()] = unit
    if missing:
        raise ValueError(f'missing host commands for {sorted(missing)}')
    if headers:
        names = {Path(path).name for path in headers}
        with subprocess.Popen(['ninja', '-t', 'deps'], cwd=database, text=True, stdout=subprocess.PIPE) as deps:
            unit = None
            for line in deps.stdout:
                if not line.startswith('    '):
                    obj, _, state = line.rstrip().partition(': #deps ')
                    unit = objects.get((database / obj).resolve()) if state.endswith('(VALID)') else None
                elif unit:
                    name = line[4:].rstrip('\n')
                    if name.rpartition('/')[-1] in names:
                        path = (database / name).resolve()
                        if path.is_relative_to(root) and (key := str(path.relative_to(root))) in headers:
                            headers[key].add(unit)
        if deps.returncode:
            raise ValueError('ninja -t deps failed, rebuild the host targets first')
    for header, providers in sorted(headers.items(), key=lambda item: (len(item[1]), item[0])):
        if not providers:
            raise ValueError(f'no valid host Ninja dependencies for {header}, build an includer first')
        unit = min(providers, key=lambda name: (name not in targets, name))
        targets.setdefault(unit, []).append(header)
    return targets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checker', type=Path, default=Path('workspace/runtime-check/dnds-pointer-check'))
    parser.add_argument('--database', type=Path, default=Path('build'))
    parser.add_argument('--jobs', type=int, default=1)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--ci', action='store_true', help='Check a bounded set of production entries')
    mode.add_argument('--since', metavar='REV', help='Also reject other pointer declarations on changed lines')
    mode.add_argument('--ninja-since', metavar='REV', help='Only check changed host APIs via built Ninja dependencies')
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    database = args.database.resolve()
    checker = args.checker.resolve()
    root = Path.cwd().resolve()
    commands = json.loads((database / 'compile_commands.json').read_text())
    units = sorted({str(path.relative_to(root)) for row in commands
                    if (path := (Path(row['directory']) / row['file']).resolve()).is_relative_to(root / 'src')
                    and path.suffix in HOST})
    setup = [MIGRATION, 'src/Geom/Transition/NativeMeshTransition.cpp', 'src/Geom/Setup/EntityHaloBatch.cpp']
    smoke = [MIGRATION, 'src/Cauchy/Discretization/FiniteVolume_LimitedVRExecution.cpp',
             'src/CFV/Operators/CartesianReconstruction.cpp']
    if not args.ninja_since:
        for name in set(setup + smoke):
            if name not in units or not Path(name).is_file():
                raise ValueError(f'missing host command or source for {name}')
    records = []
    if args.ci:
        records += run(checker, database, setup, SETUP)
        records += run(checker, database, smoke, NATIVE, containers=True)
        print(f'CI checked {len(set(setup + smoke))} distinct host translation units')
    else:
        base = args.since or args.ninja_since
        changed = changed_lines(base) if base else {}
        if args.ninja_since:
            targets = ninja_targets(database, commands, root, changed)
            units = sorted(targets)
        else:
            targets = {name: ['src'] for name in units}
            if args.since:
                # This single batch still requires all the pinned setup
                # declarations. Keep production findings from these TUs too.
                checked = run(checker, database, setup, ('src', *SETUP), details=True)
                for line in checked:
                    if record := select(line, root, changed, full=True, setup=True):
                        records.append(record)
                for name in setup:
                    del targets[name]
            else:
                records += run(checker, database, setup, SETUP)

        def inspect(unit):
            checked = run(checker, database, [unit], targets[unit], containers=not base, details=bool(base))
            if base:
                return [record for line in checked if (record := select(line, root, changed, full=bool(args.since)))]
            return [line for line in checked if location(line, root)[0].startswith(PREFIXES)]

        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for group in pool.map(inspect, targets):
                records.extend(group)
        if args.ninja_since:
            print(f'Checked {sum(map(len, targets.values()))} changed host files via {len(units)} Ninja translation units')
        else:
            print(f'Checked {len(units)} host translation units under src')
    # Identical headers may be instantiated by several translation units.
    for line in sorted(set(records)):
        print(line)
    return int(any(line.startswith('POINTER ') for line in records))


@lru_cache(maxsize=8192)
def source_name(path, root):
    return str(Path(path).resolve().relative_to(root))


def location(line, root):
    match = re.match(r'^\w+ (.+?):(\d+):\d+ ', line)
    if not match:
        raise ValueError(f'unrecognized checker output {line}')
    return source_name(match[1], root), int(match[2])


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        sys.exit(2)
