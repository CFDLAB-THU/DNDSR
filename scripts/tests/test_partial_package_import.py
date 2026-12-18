"""Exercise package import policy without loading native solver libraries."""
import importlib
from pathlib import Path
import shutil
import sys
import tempfile
import unittest


class PartialPackageImportTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.name = '_dndsr_partial_import_fixture'
        self.package = self.root / self.name
        self.package.mkdir()
        source = Path(__file__).resolve(
        ).parents[2] / 'python/DNDSR/__init__.py'
        shutil.copyfile(source, self.package / '__init__.py')
        for name in ('DNDS', 'Geom'):
            (self.package / (name + '.py')).write_text('ready = True\n')
        sys.path.insert(0, str(self.root))

    def tearDown(self):
        sys.path.remove(str(self.root))
        for key in list(sys.modules):
            if key == self.name or key.startswith(self.name + '.'):
                del sys.modules[key]
        self.temporary.cleanup()

    def test_missing_solver_does_not_block_geometry(self):
        package = importlib.import_module(self.name)
        self.assertTrue(package.Geom.ready)
        self.assertTrue(package.DNDS.ready)
        self.assertNotIn(self.name + '.CFV', sys.modules)
        with self.assertRaises(ModuleNotFoundError):
            _ = package.CFV
        self.assertTrue(package.Geom.ready)
        with self.assertRaises(AttributeError):
            _ = package.UnknownComponent

    def test_explicit_solver_access_keeps_existing_spellings(self):
        for name in ('CFV', 'EulerP'):
            (self.package / (name + '.py')).write_text('ready = True\n')
        cauchy = self.package / 'Cauchy'
        (cauchy / '_ext').mkdir(parents=True)
        (cauchy / '_ext/cauchy_pybind11.fixture.so').touch()
        (cauchy / '__init__.py').write_text('ready = True\n')
        package = importlib.import_module(self.name)
        for name in ('CFV', 'EulerP', 'Cauchy'):
            self.assertIn(name, dir(package))
            self.assertNotIn(self.name + '.' + name, sys.modules)
            self.assertTrue(getattr(package, name).ready)
            self.assertIs(getattr(package, name),
                          importlib.import_module('.' + name, self.name))
        namespace = {}
        exec(f'from {self.name} import CFV, EulerP, Cauchy', namespace)
        self.assertIs(namespace['CFV'], package.CFV)


if __name__ == '__main__':
    unittest.main()
