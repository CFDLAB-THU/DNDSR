import pathlib
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from check_host import check_phase_order

if not __debug__:
    raise RuntimeError('communication checker fixtures need Python assertions enabled')

exe, root = sys.argv[1:]
a = str(pathlib.Path(root) / 'a.cpp')
b = str(pathlib.Path(root) / 'b.cpp')
def run(*args):
    return subprocess.run([exe, *args, a, b, '--', '-std=c++17'], text=True, capture_output=True)
r = run('--fail-on-findings')
assert r.returncode == 1, (r.returncode, r.stdout, r.stderr)
assert 'EFFECT ' + b + ':2:' in r.stdout and 'MPI_Allreduce' in r.stdout, r.stdout
for root_name in ('first_error', 'other_error'):
    assert f'distributed failure: DNDS::MPI::AbortIfSolverFailure [root {root_name}]' in r.stdout, r.stdout
parallel = run('--fail-on-findings', '--jobs=2')
assert parallel.returncode == r.returncode and parallel.stdout == r.stdout, (parallel.stdout, parallel.stderr)
assert run('--jobs=0').returncode == 2
missing = subprocess.run([exe, '--jobs=2', a, b + '.absent.cpp', '--', '-std=c++17'], text=True, capture_output=True)
assert missing.returncode == 2 and 'SUMMARY ' not in missing.stdout, (missing.stdout, missing.stderr)
# A combined inventory reports one shortest witness per callee. Several
# roots reach remote(), so check the precise route in its own invocation.
direct = run('--fail-on-findings', '--root-filter=forbidden')
assert direct.returncode == 1 and 'via ' + a + ':5:' in direct.stdout, direct.stdout
# Make remote itself a second root in the provider TU. File selection
# must preserve the wall caller's path through it while leaving that TU
# available as a provider.
selected = run('--fail-on-findings', '--additional-root=remote', '--root-file=' + a)
assert selected.returncode == 1 and 'ROOT ' + b + ':' not in selected.stdout, selected.stdout
assert 'EFFECT ' + b + ':2:' in selected.stdout and '[root remote]' not in selected.stdout, selected.stdout
assert run('--fail-on-findings', '--root-file=' + a + '.missing').returncode == 2
assert 'UNKNOWN ' + a + ':6:' in r.stdout, r.stdout
assert 'implicit destructor: Guard' in r.stdout, r.stdout
r = run('--fail-on-findings', '--root-filter=instance')
assert r.returncode == 1 and 'via ' + a + ':9:' in r.stdout, r.stdout
r = run('--fail-on-findings', '--root-filter=allowed')
assert r.returncode == 0, (r.stdout, r.stderr)
assert 'EFFECT ' not in r.stdout and 'UNKNOWN ' not in r.stdout, r.stdout
r = run('--fail-on-findings', '--root-filter=compare_groups')
assert r.returncode == 0 and 'ROOT ' in r.stdout, (r.stdout, r.stderr)
phases = str(pathlib.Path(root) / 'phases.cpp')
def check_phase(name):
    return subprocess.run([exe, '--annotated-only', '--fail-on-findings',
                           '--root-filter=' + name, phases, b, '--', '-std=c++17'],
                          text=True, capture_output=True)
r = check_phase('clean_phases')
assert r.returncode == 0 and 'findings=0' in r.stdout, (r.stdout, r.stderr)
r = check_phase('leaking_phases')
assert r.returncode == 1 and 'EFFECT ' + b + ':2:' in r.stdout, (r.stdout, r.stderr)
assert 'Mesh::hidden_post' in r.stdout and 'MPI_Allreduce' in r.stdout, r.stdout
for root_name in ('dynamic_list', 'pointer_argument'):
    r = check_phase(root_name)
    assert r.returncode == 1 and 'indirect/callback dispatch' in r.stdout, (r.stdout, r.stderr)
r = run()
assert r.returncode == 0, (r.stdout, r.stderr)
r = run('--annotated-only', '--additional-root=register_callback::lambda@',
        '--root-filter=register_callback', '--fail-on-findings')
assert r.returncode == 1 and 'register_callback::lambda@11:' in r.stdout, (r.stdout, r.stderr)
assert 'MPI_Allreduce' in r.stdout and 'EFFECT ' + b in r.stdout, r.stdout
r = run('--annotated-only', '--additional-root=same_signature::lambda@',
        '--root-filter=same_signature', '--fail-on-findings')
assert r.returncode == 1 and r.stdout.count('ROOT ') == 2, (r.stdout, r.stderr)
assert 'EFFECT ' + b in r.stdout, r.stdout
for owner in ('outer', 'captured'):
    r = run('--annotated-only', '--root-filter=' + owner, '--fail-on-findings')
    assert r.returncode == 1 and 'EFFECT ' + b in r.stdout, (owner, r.stdout, r.stderr)
types = str(pathlib.Path(root) / 'types.cpp')
impl = str(pathlib.Path(root) / 'types_impl.cpp')
def types_run(*args):
    return subprocess.run([exe, '--annotated-only', *args, types, impl, '--', '-std=c++17'], text=True, capture_output=True)
for root_name, line, expected in [
    ('communicator', 11, 'distributed capability'),
    ('result', 6, 'member pending'),
    ('Operator::run', 13, 'operator member pending'),
    ('callbacks', 14, 'callback type'),
    ('lambda', 15, 'lambda callback'),
    ('dynamic', 16, 'virtual dispatch'),
    ('drain', 17, 'engine-wide drain'),
    ('temporary', 19, 'temporary destructor'),
]:
    r = types_run('--fail-on-findings', '--root-filter=' + root_name)
    assert r.returncode == 1 and expected in r.stdout, (root_name, r.returncode, r.stdout, r.stderr)
    assert types + ':' + str(line) + ':' in r.stdout, (root_name, r.stdout)
    if root_name == 'temporary':
        assert 'EFFECT ' + impl + ':4:' in r.stdout, r.stdout
r = types_run('--fail-on-findings', '--root-filter=good')
assert r.returncode == 0, (r.stdout, r.stderr)
r = types_run('--fail-on-findings', '--root-filter=borrow_object')
assert r.returncode == 0 and 'EFFECT ' not in r.stdout, (r.stdout, r.stderr)
for root_name in ('own_object', 'extend_object'):
    r = types_run('--fail-on-findings', '--root-filter=' + root_name)
    assert r.returncode == 1 and 'EFFECT ' + impl + ':4:' in r.stdout, (root_name, r.stdout, r.stderr)
r = types_run('--fail-on-findings', '--root-filter=no_such_root')
assert r.returncode == 2 and 'No local roots matched' in r.stderr, (r.stdout, r.stderr)
r = types_run('--fail-on-findings', '--root-filter=gpu')
assert r.returncode == 1 and 'distributed capability' in r.stdout, r.stdout
assert types + ':25:' in r.stdout and types + ':24:' in r.stdout, r.stdout
r = types_run('--fail-on-findings', '--root-filter=local_gpu_reduce')
assert r.returncode == 0, (r.stdout, r.stderr)
for root_name, line, expected in [
    ('batch', 35, 'TransferBatch'),
    ('reduction', 36, 'GlobalReductionBinding'),
    ('engine_parameter', 37, 'EagerEngine'),
    ('engine_lock', 38, 'runtime progress/capability'),
    ('transfer_submit', 39, 'distributed submission/progress/wait'),
    ('mpi_wrappers', 40, 'MPI wrapper'),
    ('transfer_wait', 42, 'distributed submission/progress/wait'),
]:
    r = types_run('--fail-on-findings', '--root-filter=' + root_name)
    assert r.returncode == 1 and expected in r.stdout, (root_name, r.stdout, r.stderr)
    assert types + ':' + str(line) + ':' in r.stdout, (root_name, r.stdout)
r = types_run('--fail-on-findings', '--root-filter=engine_lock')
assert 'LockEngine' in r.stdout and 'RegisterProgress' in r.stdout, r.stdout
r = types_run('--fail-on-findings', '--root-filter=rank_queries')
assert r.returncode == 0 and 'EFFECT ' not in r.stdout, (r.stdout, r.stderr)
r = types_run('--fail-on-findings', '--root-filter=local_clock')
assert r.returncode == 0 and 'EFFECT ' not in r.stdout, (r.stdout, r.stderr)

loops = str(pathlib.Path(root) / 'loops.cpp')
r = subprocess.run([exe, '--annotated-only', '--loop-owner=visit_', loops, b, '--', '-std=c++17'],
                   text=True, capture_output=True)
assert r.returncode == 0, (r.stdout, r.stderr)
assert 'LOOP-SUMMARY loops=4 candidates=2' in r.stdout, r.stdout
assert 'LOOP-WAIT ' + loops + ':12:' in r.stdout, r.stdout
assert 'LOOP-WAIT ' + loops + ':18:' in r.stdout, r.stdout
assert r.stdout.count('via ' + b + ':2:') == 2, r.stdout
assert 'via ' + loops + ':13:' not in r.stdout and 'via ' + loops + ':14:' not in r.stdout, r.stdout
r = subprocess.run([exe, '--annotated-only', '--loop-owner=*', loops, b, '--', '-std=c++17'],
                   text=True, capture_output=True)
assert r.returncode == 0 and 'LOOP-SUMMARY loops=4 candidates=2' in r.stdout, (r.stdout, r.stderr)

# Sibling providers have no lexical loop. Report every call site in numeric
# source order, including a second occurrence of the same provider. Strict
# mode still checks just the independent local root.
sequence = str(pathlib.Path(root) / 'sequence.cpp')
def check_sequence(*args):
    return subprocess.run([exe, '--annotated-only', '--fail-on-findings', '--loop-owner=*',
                           *args, sequence, b, '--', '-std=c++17'], text=True, capture_output=True)
r = check_sequence('--phase-owner=split_batches', '--phase-owner=Setup::local_only')
assert r.returncode == 0, (r.stdout, r.stderr)
assert 'LOOP-SUMMARY loops=0 candidates=0' in r.stdout, r.stdout
assert 'PHASE-SUMMARY owners=2 candidates=3 unmatched=0' in r.stdout, r.stdout
assert [line for line in r.stdout.splitlines() if line.startswith('PHASE-WAIT ')] == [
    f'PHASE-WAIT {sequence}:{line}:5 Setup::split_batches' for line in (9, 11, 12)], r.stdout
assert r.stdout.count('via ' + b + ':2:') == 3, r.stdout
parallel = check_sequence('--jobs=2', '--phase-owner=split_batches', '--phase-owner=Setup::local_only')
assert parallel.returncode == 0 and parallel.stdout == r.stdout, (parallel.stdout, parallel.stderr)
r = check_sequence('--phase-owner=absent')
assert r.returncode == 0 and 'PHASE-UNMATCHED absent' in r.stdout, (r.stdout, r.stderr)
assert 'PHASE-SUMMARY owners=0 candidates=0 unmatched=1' in r.stdout, r.stdout
assert 'PHASE-' not in check_sequence().stdout
r = check_sequence('--phase-owner=split_batches', '--phase-calls')
assert r.returncode == 0, r.stderr
assert [line for line in r.stdout.splitlines() if line.startswith('PHASE-CALL ')] == [
    f'PHASE-CALL {sequence}:{line}:5 {callee}' for line, callee in
    [(9, 'Setup::tree'), (10, 'MPI_Iallreduce'), (11, 'Setup::volume'), (12, 'Setup::tree')]], r.stdout
assert 'PHASE-CALL ' not in parallel.stdout

# The controller may post between independent calls. The policy must
# reject an early join, a missing call, a moved start and partial output.
expected = {'Setup::split_batches': (pathlib.Path(sequence), [
    'Setup::tree', 'MPI_Iallreduce', 'Setup::volume', 'Setup::tree'])}
lines = r.stdout.splitlines()
check_phase_order(lines, expected, {'MPI_Wait'})
start = next(i for i, row in enumerate(lines) if row.startswith('PHASE-CALL ') and row.endswith(' MPI_Iallreduce'))
end = next(i for i, row in enumerate(lines) if row.startswith('PHASE-SUMMARY '))
for broken in (lines[:start] + lines[start + 1:],
               lines[:start] + [f'PHASE-CALL {sequence}:9:7 MPI_Wait'] + lines[start:],
               lines[:start] + lines[start + 1:end] + [lines[start]] + lines[end:],
               lines[:end]):
    try:
        check_phase_order(broken, expected, {'MPI_Wait'})
    except ValueError:
        continue
    raise AssertionError('broken phase sequence passed')

# The call list itself is still correct when an extra helper joins a
# request early. Follow its wait into b.cpp even outside any loop.
def check_window(owner, expected, end, allowed, reject):
    owner = 'Setup::' + owner
    result = check_sequence('--phase-owner=' + owner, '--phase-calls')
    assert result.returncode == 0, result.stderr
    providers = {owner: (pathlib.Path(sequence), expected)}
    windows = {owner: {'MPI_Iallreduce': (end, allowed)}}
    rows = result.stdout.splitlines()
    check_phase_order(rows, providers, set())
    try:
        check_phase_order(rows, providers, set(), in_flight=windows)
    except ValueError as exc:
        assert reject and 'unexpected wait through Setup::hidden_join' in str(exc), exc
        assert 'via ' + b + ':2:' in result.stdout
    else:
        assert not reject, result.stdout


submit = ['Setup::tree', 'MPI_Iallreduce']
check_window('submit_and_return', submit, None, set(), False)
check_window('submit_and_block', submit, None, set(), True)
check_window('split_batches', submit + ['Setup::volume', 'Setup::tree'], 'Setup::tree', {'Setup::volume'}, False)
check_window('serialized', ['MPI_Iallreduce', 'Setup::volume', 'Setup::tree'], 'Setup::tree', {'Setup::volume'}, True)

# Looking inside an actual system header is opt-in. An effect inside a
# definition and a declaration without a body must still fail strict mode.
include = pathlib.Path(root) / 'include'
system = include / 'checked_system.hpp'
inspect = pathlib.Path(root) / 'inspect.cpp'
def check_system(name, *opts):
    return subprocess.run([exe, '--annotated-only', '--fail-on-findings',
                           '--root-filter=' + name, *opts, str(inspect),
                           '--', '-std=c++17', '-isystem', str(include)],
                          text=True, capture_output=True)
inspect_option = '--inspect-system-header=' + system.name
r = check_system('inspect_clean')
assert r.returncode == 1 and 'UNKNOWN ' + str(inspect) + ':4:' in r.stdout, (r.stdout, r.stderr)
r = check_system('inspect_clean', inspect_option)
assert r.returncode == 0 and 'reachable=2 findings=0' in r.stdout, (r.stdout, r.stderr)
r = check_system('inspect_leak', inspect_option)
assert r.returncode == 1 and 'MPI_Allreduce' in r.stdout, (r.stdout, r.stderr)
assert 'EFFECT ' + str(system) + ':4:' in r.stdout and 'via ' + str(inspect) + ':5:' in r.stdout, r.stdout
r = check_system('inspect_opaque', inspect_option)
assert r.returncode == 1 and 'UNKNOWN ' + str(inspect) + ':6:' in r.stdout, (r.stdout, r.stderr)
assert 'opaque/unparsed: system_incomplete' in r.stdout, r.stdout

for name, diagnostic in (('raw_group', 'distributed capability'), ('leaked_lane', 'engine-wide drain')):
    r = types_run('--fail-on-findings', '--root-filter=' + name)
    assert r.returncode == 1 and diagnostic in r.stdout, (r.stdout, r.stderr)
r = types_run('--fail-on-findings', '--root-filter=restricted_lane')
assert r.returncode == 0 and 'findings=0' in r.stdout, (r.stdout, r.stderr)
r = subprocess.run([exe, '--fail-on-findings', '--root-filter=unmarked_method', types,
                    '--', '-std=c++17'], text=True, capture_output=True)
assert r.returncode == 1 and 'ExecutionStream' in r.stdout and 'distributed capability' in r.stdout, (r.stdout, r.stderr)

# A typed callback inside a per-domain driver is an error even when
# neither function is annotated as a local root. The post-loop agreement
# and a nonblocking initiation are outside this wait-only rule.
def group_callbacks(*options, flags=()):
    source = str(pathlib.Path(root) / 'group_callbacks.cpp')
    return subprocess.run([exe, '--annotated-only', *options, source, b,
                           '--', '-std=c++17', *flags], text=True, capture_output=True)


gate = '--forbid-loop-waits=Setup::PrepareGroups'
bad = ('-DBLOCKING_PROVIDER',)
r = group_callbacks(gate)
assert r.returncode == 0 and 'LOOP-GATE rejected=0 unmatched=0' in r.stdout, (r.stdout, r.stderr)
r = group_callbacks(gate, flags=bad)
assert r.returncode == 1 and 'LOOP-GATE rejected=1 unmatched=0' in r.stdout, (r.stdout, r.stderr)
assert 'FORBIDDEN-LOOP-WAIT ' in r.stdout and 'Setup::wall_provider' in r.stdout and 'MPI_Allreduce' in r.stdout
parallel = group_callbacks(gate, '--jobs=2', flags=bad)
assert parallel.returncode == 1 and parallel.stdout == r.stdout
r = group_callbacks(gate, '--forbid-loop-waits=Setup::missing')
assert r.returncode == 2 and 'NO-LOOP-MATCH Setup::missing' in r.stderr, (r.stdout, r.stderr)
r = group_callbacks('--loop-owner=PrepareGroups', flags=bad)
assert r.returncode == 0 and 'LOOP-WAIT ' in r.stdout and 'LOOP-GATE ' not in r.stdout

# A readiness test, a stream fence and a distributed wait can all be
# reached through one call. The shortest poll must not hide the wait.
observations = str(pathlib.Path(root) / 'observations.cpp')


def observe(*options):
    return subprocess.run([exe, '--annotated-only', *options, observations,
                           '--', '-std=c++17'], text=True, capture_output=True)


r = observe('--forbid-loop-waits=create_communicators', '--forbid-loop-waits=prepare',
            '--forbid-loop-waits=visit', '--phase-owner=observe')
assert r.returncode == 1 and 'LOOP-GATE rejected=3 unmatched=0' in r.stdout, (r.stdout, r.stderr)
for line, name in [(22, 'MPI_Comm_create_group'), (26, 'MPI_Testall')]:
    assert any(f'via {observations}:{line}:' in row and row.endswith(name)
               for row in r.stdout.splitlines()), r.stdout
for label in ('FORBIDDEN-LOOP-WAIT', 'LOOP-POLL', 'LOOP-FENCE'):
    assert f'{label} {observations}:54:33 visit' in r.stdout, r.stdout
assert [row for row in r.stdout.splitlines() if row.startswith('PHASE-WAIT ')] == [
    f'PHASE-WAIT {observations}:{site} observe' for site in ('42:15', '43:33', '44:22', '45:23')], r.stdout

# Nonblocking communicator creation is not a wait. One-shot progress,
# unrelated flags and unproven event provenance remain reviewable.
r = observe('--forbid-loop-waits=progress', '--forbid-loop-waits=independent_flags', '--phase-owner=progress')
assert r.returncode == 0 and 'LOOP-GATE rejected=0 unmatched=0' in r.stdout, (r.stdout, r.stderr)
assert 'LOOP-SUMMARY loops=3 candidates=0 polls=4 fences=1' in r.stdout, r.stdout
assert 'PHASE-SUMMARY owners=1 candidates=0 unmatched=0 polls=2 fences=1' in r.stdout, r.stdout
assert f'PHASE-FENCE {observations}:37:15 progress' in r.stdout, r.stdout
assert f'PHASE-POLL {observations}:35:9 progress' in r.stdout, r.stdout
assert f'PHASE-POLL {observations}:36:19 progress' in r.stdout, r.stdout

# A local variable preserves the producer only until it may be rebound.
r = observe('--phase-owner=saved_events')
assert r.returncode == 0 and 'candidates=2 unmatched=0 polls=0 fences=1' in r.stdout, (r.stdout, r.stderr)
assert f'PHASE-WAIT {observations}:74:9 saved_events' in r.stdout, r.stdout
assert f'PHASE-WAIT {observations}:75:25 saved_events' in r.stdout, r.stdout
assert f'PHASE-FENCE {observations}:78:12 saved_events' in r.stdout, r.stdout

r = observe('--forbid-loop-waits=inside_callback')
assert r.returncode == 1 and 'LOOP-GATE rejected=1 unmatched=0' in r.stdout, (r.stdout, r.stderr)
assert 'inside_callback::lambda@' in r.stdout and 'MPI_Testall' in r.stdout
r = observe('--forbid-loop-waits=inside_call')
assert r.returncode == 2 and 'NO-LOOP-MATCH inside_call' in r.stderr

r = observe('--fail-on-findings', '--root-filter=local_fence')
assert r.returncode == 0 and 'findings=0' in r.stdout, (r.stdout, r.stderr)
for name, site, diagnostic in [('unchecked', '56:63', 'stream event producer requires review'),
                               ('local_poll', '57:55', 'MPI/NCCL: MPI_Test'),
                               ('distributed_join', '58:81', 'distributed wait: DNDS::Runtime::StreamEvent::WaitHost')]:
    r = observe('--fail-on-findings', '--root-filter=' + name)
    assert r.returncode == 1 and f'{observations}:{site} {diagnostic}' in r.stdout, (r.stdout, r.stderr)
