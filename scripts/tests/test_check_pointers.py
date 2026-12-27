"""Pointer policy runner checks without LibTooling or a solver build."""
import importlib.util
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


source = Path(__file__).resolve().parents[1] / 'diagnostics/runtime_check/check_pointers.py'
spec = importlib.util.spec_from_file_location('check_pointers', source)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class PointerRunnerTest(unittest.TestCase):
    def test_written_types_and_stable_names_are_separate_sites(self):
        root = Path.cwd().resolve()
        file = 'src/Cauchy/API.hpp'
        for name, start, end in ((3, 2, 2), (6, 9, 10)):
            record = f'POINTER {file}:{name}:1 result Read type=int *'
            line = record + f' policy=raw:{start}:{end}'
            for hit in (name, start, end):
                self.assertEqual(runner.select(line, root, {file: {hit}}, full=True), record)
            self.assertIsNone(runner.select(line, root, {file: {7}}, full=True))
        with self.assertRaises(ValueError):
            runner.select(record, root, {}, full=True)

    def test_since_uses_each_unit_once_and_keeps_production_contracts(self):
        root = Path.cwd().resolve()
        names = [runner.MIGRATION, 'src/Geom/Transition/NativeMeshTransition.cpp',
                 'src/Geom/Setup/EntityHaloBatch.cpp', 'src/CFV/Operators/CartesianReconstruction.cpp',
                 'src/Cauchy/Discretization/FiniteVolume_LimitedVRExecution.cpp', 'src/Cauchy/User.cpp']
        commands = [{'directory': str(root), 'file': name} for name in names]
        visits = []

        def inspect(checker, database, units, scopes, **kwargs):
            visits.extend(units)
            self.assertTrue(kwargs.get('details'))
            if runner.MIGRATION in units:
                self.assertTrue(set(runner.SETUP).issubset(scopes))
                return ['POINTER src/Geom/Setup/Test.hpp:3:1 field setup type=int * policy=raw:3:3',
                        'POINTER src/Geom/Plan.hpp:5:2 field outside type=Rows policy=container:5:5']
            return ['POINTER src/CFV/Test.hpp:7:1 field kept type=Rows policy=container:7:7',
                    'POINTER src/Cauchy/User.cpp:3:1 result changed type=int * policy=raw:4:4',
                    'POINTER src/Cauchy/User.cpp:6:1 result previous type=int * policy=raw:6:6']

        report = StringIO()
        with patch.object(sys, 'argv', ['checker', '--since', 'HEAD']), redirect_stdout(report), \
                patch.object(Path, 'is_file', return_value=True), patch.object(Path, 'read_text', return_value=json.dumps(commands)), \
                patch.object(runner, 'changed_lines', return_value={'src/Cauchy/User.cpp': {4}}), \
                patch.object(runner, 'run', side_effect=inspect):
            self.assertEqual(runner.main(), 1)
        self.assertCountEqual(visits, names)
        self.assertEqual(report.getvalue().count('POINTER '), 4)
        self.assertNotIn('previous', report.getvalue())
        self.assertNotIn(' policy=', report.getvalue())

    def test_ninja_selects_known_users_and_rejects_uncovered_changes(self):
        root = Path.cwd().resolve()
        build = root / 'build'
        header = 'src/Geom/Shared.hpp'
        source = 'src/Cauchy/Active.cpp'
        commands = [{'file': source, 'directory': str(root), 'output': 'build/active.o'},
                    {'file': 'src/CFV/Legacy.cpp', 'directory': str(root), 'command': 'c++ -o build/legacy.o'}]
        log = ''.join(f'{name}.o: #deps 1, deps mtime 1 (VALID)\n    {root / header}\n'
                      for name in ('active', 'legacy'))
        meta = SimpleNamespace(stdout=StringIO(log), returncode=0)
        with patch.object(subprocess, 'Popen', return_value=nullcontext(meta)):
            targets = runner.ninja_targets(build, commands, root, {source: {1}, header: {3}})
        self.assertEqual(targets, {source: [source, header]})
        with self.assertRaises(ValueError):
            runner.ninja_targets(build, commands, root, {'src/Geom/Unknown.cpp': {1}})
        meta.stdout = StringIO(log.replace('VALID', 'STALE'))
        with patch.object(subprocess, 'Popen', return_value=nullcontext(meta)), self.assertRaises(ValueError):
            runner.ninja_targets(build, commands, root, {header: {3}})

    def test_changed_lines_use_unquoted_paths_and_skip_deletions(self):
        # --numstat -z --patch. A line of source that begins with ++
        # must not redirect a second hunk to another file.
        diff = ('2\t1\tsrc/a b.cpp\0'
                '1\t0\tsrc/é.hpp\0'
                '0\t1\tsrc/deleted.cpp\0\0'
                'diff --git a/src/a b.cpp b/src/a b.cpp\n'
                '--- a/src/a b.cpp\t\n+++ b/src/a b.cpp\t\n'
                '@@ -1 +1 @@\n-old\n+++ b/not-a-file\n'
                '@@ -6,0 +7 @@\n+int *field;\n'
                'diff --git a/quoted b/quoted\n'
                '--- /dev/null\n+++ "b/src/\\303\\251.hpp"\n'
                '@@ -0,0 +1 @@\n+int *Get();\n'
                'diff --git a/src/deleted.cpp b/src/deleted.cpp\n'
                '--- a/src/deleted.cpp\n+++ /dev/null\n@@ -1 +0,0 @@\n-old\n')
        self.assertEqual(runner.changed_hunks(diff), {'src/a b.cpp': {1, 7}, 'src/é.hpp': {1}})
        self.assertEqual(runner.changed_hunks(''), {})

    def test_incomplete_diff_cannot_pass(self):
        for diff in ('1\t0\tsrc/new.hpp\0\0', '1\t0\tsrc/new.hpp\0\0diff --git a/src/new.hpp b/src/new.hpp\n'):
            with self.subTest(diff=diff), self.assertRaises(ValueError):
                runner.changed_hunks(diff)

    def test_status_and_counts_must_match_the_records(self):
        record = 'POINTER src/a.cpp:1:2 field X::value type=int *'
        for status, findings, exemptions in ((1, 1, 0), (0, 1, 0), (1, 2, 0), (1, 1, 1)):
            summary = f'SUMMARY declarations=2 findings={findings} exemptions={exemptions}'
            reply = subprocess.CompletedProcess([], status, stdout=record + '\n' + summary, stderr='')
            with self.subTest(status=status, summary=summary), patch.object(runner.subprocess, 'run', return_value=reply):
                if (status, findings, exemptions) == (1, 1, 0):
                    self.assertEqual(runner.run('checker', 'build', ['src/a.cpp'], ['src']), [record])
                else:
                    with self.assertRaises(ValueError):
                        runner.run('checker', 'build', ['src/a.cpp'], ['src'])


if __name__ == '__main__':
    unittest.main()
