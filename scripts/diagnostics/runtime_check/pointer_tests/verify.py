"""Self-contained Clang fixtures for the raw-pointer API contract."""
from collections import Counter
from pathlib import Path
import re
import subprocess
import sys

if not __debug__:
    raise RuntimeError('pointer checker fixtures need Python assertions enabled')

exe = Path(sys.argv[1]).resolve()
root = Path(sys.argv[2]).resolve()
bad = root / 'bad.cpp'
good = root / 'good.cpp'


def run(*files, options=(), flags=(), status=0):
    command = [exe, *options, *files, '--', '-std=c++17', '-isystem', root / 'system', *flags]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    assert result.returncode == status, (command, result.returncode, result.stdout, result.stderr)
    assert ('SUMMARY ' in result.stdout) == (status != 2), (command, result.stdout)
    return result.stdout


def findings(output):
    lines = [line for line in output.splitlines() if line.startswith('POINTER ')]
    assert f'findings={len(lines)} ' in output, output
    return lines


def check_sites(output, expected):
    lines = findings(output)
    actual = Counter()
    for line in lines:
        match = re.match(r'POINTER (.*):(\d+):(\d+) (.*?) type=(.+)', line)
        assert match and Path(match[1]) == bad, line
        actual[int(match[2])] += 1
    source = bad.read_text().splitlines()
    wanted = Counter()
    for text, count in expected.items():
        matches = [i for i, line in enumerate(source, 1) if text in line]
        assert len(matches) == 1, (text, matches)
        wanted[matches[0]] += count
    assert actual == wanted, (actual - wanted, wanted - actual, lines)


strict = ('--fail-on-findings',)
container = (*strict, '--container-only')
direct = {
    'Rows output': 1, 'static Indices *offsets': 1, 'Rows Read(': 3,
    'Borrow<R::Array<T>> sink': 1, 'std::vector<T> *field': 1,
    'T Identity(': 2, 'auto lambda': 2, 'auto instantiate': 1,
}
nested = {
    'std::optional<Rows> hidden': 1, 'gradients': 1, 'arguments': 1,
    'std::optional<Borrow<std::vector<T>>> vectors': 1,
}
all_sites = {
    **direct, **nested, 'Rows Read(': 5, 'buffers': 1, 'void *opaque': 1,
    'Callback callback;': 1, '*fixed': 1, 'void Raw(': 1, '*EmptyReason': 1,
    '*WrongCategory': 1, '*OnlyResult': 1, 'T *Get(': 2,
}
report = run(bad, good)
check_sites(report, all_sites)
assert report == run(bad, good, options=strict, status=1)
for fragment in ('Layout::hidden', 'result Identity', 'parameter #2 Read::rows',
                 'parameter #1 OnlyResult::unreviewed', 'ArrayHandle<double>',
                 'Callback (canonical: int (*)(const char *))'):
    assert fragment in report, (fragment, report)
check_sites(run(bad, options=container, status=1), {**direct, **nested})
check_sites(run(bad, options=(*container, '--top-level'), status=1), direct)
check_sites(run(bad, options=('--locals',)), {**all_sites, 'T *scratch': 1, 'auto *pointer': 1})
clean = run(bad, good, options=(*strict, '--scope=' + str(good)))
assert not findings(clean) and 'exemptions=4' in clean, clean
assert 'buffer:points into pinned staging' in clean, clean
assert 'abi:signature required' in clean, clean
assert 'low-level:implementing the buffer view' in clean, clean
assert not findings(run(good, options=strict))
# Every requested scope must actually contribute a declaration.
run(good, options=(*strict, '--scope=' + str(good), '--scope=' + str(bad)), status=2)
run(good, options=('--scope=' + str(root / 'absent.hpp'),), status=2)
run(bad, root / 'missing.cpp', options=container, status=2)
gpu = findings(run(root / 'gpu.cu', options=strict,
                   flags=('--cuda-host-only', '-nocudainc', '-nocudalib'), status=1))
assert len(gpu) == 4 and all('Host' in s or 'Dual' in s for s in gpu), gpu
# A template can have both an obvious pointer and one that exists only
# in one concrete specialization. Coalescing must preserve the latter.
coverage = root / 'coverage.cpp'
exposed = root / 'exposed.inc'
expanded = findings(run(coverage))
assert len(expanded) == 12, expanded
assert sum('::source type=' in line for line in expanded) == 3, expanded
collapsed = findings(run(coverage, options=(*strict, '--unique-sites'), status=1))
assert len(collapsed) == 10, collapsed
assert sum('::opaque type=' in line for line in collapsed) == 1, collapsed
assert sum('::source type=' in line for line in collapsed) == 1, collapsed
for name in ('global API::published', 'global API::worker', 'global API::argument',
             'global API::result', 'field API::Plan::nested', 'field API::Plan::raw'):
    assert any(name in line for line in collapsed), (name, collapsed)
wrapped = findings(run(coverage, options=(*container, '--unique-sites'), status=1))
assert len(wrapped) == 8 and not any('::raw ' in line or '::worker ' in line for line in wrapped), wrapped
top = findings(run(coverage, options=(*container, '--unique-sites', '--top-level'), status=1))
assert len(top) == 5 and not any('function<' in line for line in top), top
# A #included member list is in scope even when the surrounding record
# is not. Macro-generated members are attributed to their expansion.
selected = findings(run(coverage, options=(*container, '--scope=' + str(exposed)), status=1))
assert len(selected) == 2, selected
assert str(exposed) + ':1:' in selected[0] and 'Plan::owner' in selected[0], selected
assert str(exposed) + ':3:' in selected[1] and 'Plan::indices' in selected[1], selected
assert len(findings(run(coverage, options=('--scope=' + str(coverage),)))) == 10

# Keep identifier locations stable while also checking declaration types.
# The return of Fetch follows all its arguments, so a range from name to
# return type would incorrectly blame edits to the count parameter.
multiline = root / 'multiline.cpp'
source = multiline.read_text().splitlines()
policy = findings(run(multiline, options=(*strict, '--unique-sites', '--policy-details'), status=1))
assert len(policy) == 5, policy
for api, kind, begin, end in (
        ('field API::field', 'raw', 'int *', 'int *'),
        ('result API::Read', 'raw', 'const int *', 'const int *'),
        ('parameter #1 API::Read::input', 'container', 'Values *', 'Values *'),
        ('result API::Fetch', 'raw', 'const double', '*;'),
        ('::value', 'container', 'T value;', 'T value;')):
    first, last = (next(i for i, line in enumerate(source, 1) if line.strip() == token) for token in (begin, end))
    assert any(api + ' type=' in line and line.endswith(f' policy={kind}:{first}:{last}')
               for line in policy), (api, policy)
assert ' policy=' not in run(multiline)
both = findings(run(coverage, options=('--unique-sites', '--policy-details')))
assert sorted(s.rsplit(' policy=', 1)[0] for s in both if ' policy=container:' in s) == sorted(wrapped)
print('Host declarations, aliases, templates, selective gates, exemptions and CUDA exclusions passed.')
