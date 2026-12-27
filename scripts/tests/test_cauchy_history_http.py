"""Stdlib-only history protocol tests; no native solver/binding imports."""
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
MODULES = ROOT / 'python/DNDSR/Cauchy/monitor'


def load(name):
    spec = importlib.util.spec_from_file_location(
        name, MODULES / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


service, catalog = load('history_service'), load('catalog')


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.csv = self.root / 'history.csv'
        self.csv.write_text('iteration,status,time,res_rho\n1,0,0,1\n2,0,0,')
        self.index = service.HistoryIndex()

    def tearDown(self):
        self.temp.cleanup()

    def test_partial_append_rotation_filter_and_reset(self):
        first = self.index.query(self.csv, {'limit': '1'})
        self.assertEqual(first['totalRows'], 1)
        with self.csv.open('a') as f:
            f.write('.5\n3,2,1,.1\n')
        second = self.index.query(
            self.csv, {'cursor': first['nextCursor'], 'kind': 'nonlinear'})
        self.assertEqual(second['rows'][0]['iteration'], 2)
        self.assertFalse(second['hasMore'])
        (self.root / 'history_1.csv').write_text('iteration,status,time,res_rho\n4,0,2,.01\n')
        third = self.index.query(self.csv, {'cursor': second['nextCursor']})
        self.assertEqual(third['rows'][0]['iteration'], 4)
        selected = self.index.query(
            self.csv, {'start': '2', 'end': '3', 'columns': 'res_rho'})
        self.assertEqual(selected['rows'], [{'res_rho': .5}, {'res_rho': .1}])
        self.csv.write_text('iteration,status,time,res_rho\n9,0,0,2\n')
        reset = self.index.query(self.csv, {'cursor': third['nextCursor']})
        self.assertTrue(reset['reset'])
        self.assertEqual(reset['rows'][0]['iteration'], 9)

    def test_sparse_pages_and_bad_queries(self):
        self.csv.write_text('iteration,status,time,res_rho\n' +
                            ''.join(f'{i},0,{i},1\n' for i in range(1001)))
        a = self.index.query(self.csv, {'limit': '600'})
        b = self.index.query(
            self.csv, {'cursor': a['nextCursor'], 'limit': '600'})
        self.assertEqual(a['indices'] + b['indices'], list(range(1001)))
        self.assertEqual(
            len(self.index.series[str(self.csv)]['segments'][0]['offsets']), 4)
        restarted = service.HistoryIndex().query(
            self.csv, {'cursor': b['nextCursor']})
        self.assertTrue(restarted['reset'])
        self.assertEqual(restarted['indices'][0], 0)
        for args in ({'limit': '0'}, {'limit': '-1'}, {'cursor': 'bad'}, {'start': 'nan'}, {'columns': 'missing'}):
            with self.assertRaises(ValueError):
                self.index.query(self.csv, args)

    def test_remote_hub_never_reads_csv_and_recovers(self):
        self.csv.write_text(
            'iteration,status,time,res_rho\n1,0,0,1\n2,0,0,.5\n')
        config = self.root / 'resolved.json'
        config.write_text('{}')
        manifest = self.root / 'run-run-manifest.json'
        manifest.write_text(json.dumps({'resolvedConfig': str(config), 'domains': [
            {'index': 0, 'history': str(self.csv), 'boundaryIntegrations': [
                {'canonicalName': 'Wall', 'csv': str(self.csv)}]}]}))
        server = service.serve(service.Companion(
            manifest, 'test-token'), '127.0.0.1', 0)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f'http://127.0.0.1:{server.server_port}'
        try:
            with self.assertRaises(HTTPError) as failure:
                urlopen(url + '/api/v1/history/query')
            self.assertEqual(failure.exception.code, 401)
            hub = catalog.RunCatalog(
                registry_dir=self.root/'registry', state_file=self.root/'hub.json')
            with patch.object(catalog, '_read_json_safe', side_effect=AssertionError('remote hub accessed disk')):
                rid = hub.attach(url=url, token='test-token')['runId']
                data = hub.get_history(rid, max_points=0)
                self.assertEqual(data['totalRows'], 2)
                self.assertEqual(data['source'], 'http')
                with self.csv.open('a') as f:
                    f.write('3,0,0,.25\n')
                self.assertEqual(hub.get_history(rid)['totalRows'], 3)
                self.assertEqual(hub.get_boundary_history(rid)
                                 ['series']['totalRows'], 3)
                with self.csv.open('a') as f:
                    f.write('4,2,1,.2\n5,0,1,.1\n')
                sample = hub.get_history(rid, kind='nonlinear', max_points=2)
                tail = hub.get_history(
                    rid, kind='nonlinear', max_points=2, sampling='tail')
                self.assertEqual(sample['columns']['iteration'], [1, 5])
                self.assertEqual(tail['columns']['iteration'], [3, 5])
                self.assertEqual(tail['indices'], [2, 3])
                self.assertEqual(tail['totalRows'], 4)
                self.assertEqual(hub.get_boundary_history(rid, max_points=2, sampling='tail')
                                 ['series']['columns']['iteration'], [4, 5])
                self.csv.write_text('iteration,status,time,res_rho\n8,0,0,2\n')
                self.assertEqual(hub.get_history(
                    rid)['columns']['iteration'], [8])
            reloaded = catalog.RunCatalog(
                registry_dir=self.root/'registry', state_file=self.root/'hub.json')
            self.assertEqual(reloaded.get_history(
                rid)['columns']['iteration'], [8])
        finally:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_hub_names_generic_run_prefix_from_case_directory(self):
        hub = catalog.RunCatalog(
            registry_dir=self.root / 'registry', state_file=self.root / 'hub.json')
        manifest = self.root / 'Orion_M1' / 'run-run-manifest.json'
        manifest.parent.mkdir()
        manifest.write_text(json.dumps(
            {'schema': 'dndsr.cauchy.run-output.v1'}))
        local = hub.attach(path=str(manifest))
        self.assertEqual(local['label'], 'Orion_M1')
        self.assertEqual(hub.rename(local['runId'], '  M1 baseline  ')[
                         'label'], 'M1 baseline')
        with self.assertRaises(ValueError):
            hub.rename(local['runId'], '  ')
        with self.assertRaises(KeyError):
            hub.rename('missing', 'New label')
        reloaded = catalog.RunCatalog(
            registry_dir=self.root / 'registry', state_file=self.root / 'hub.json')
        self.assertEqual(reloaded.attach(path=str(manifest))
                         ['label'], 'M1 baseline')

        with patch.object(hub, '_http_request', return_value=(200, {
            'runId': 'remote-m2', 'prefix': '/cluster/data/Orion_M2/run',
        })):
            query = dict(url='http://127.0.0.1:53002', token='test-token')
            self.assertEqual(hub.attach(**query)['label'], 'Orion_M2')
            self.assertEqual(hub.attach(
                **query, label='M2 pilot')['label'], 'M2 pilot')
            self.assertEqual(hub.attach(**query)['label'], 'M2 pilot')

    def test_launch_step_matches_process_even_when_history_is_filtered(self):
        hub = catalog.RunCatalog(
            registry_dir=self.root / 'registry', state_file=self.root / 'hub.json')
        hub._upsert_from_control({'runId': 'resume', 'url': 'http://localhost',
                                  'token': 'test-token'}, 'registry')
        self.csv.write_text(
            'step,stage,iteration,status,dt,step_wall,wall\n'
            '1642,-1,-1,2,0,0,13\n1643,1,1,0,.005,,15.123456\n')
        status = {'step': 1642, 'targetSteps': 3358, 'domains': 1}
        live = {'step': 1643, 'stage': 1, 'iteration': 1,
                'status': 0, 'wall': 15.1234561}
        ring = [{'seq': 2, 'values': live}, {'seq': 3, 'values': {}}]
        probes = []

        def query(rec, method, path, params=None, **kwargs):
            if path == '/api/v1/history/query':
                return 200, self.index.query(self.csv, params)
            if path == '/api/v1/status':
                return 200, status
            self.assertEqual(path, '/api/v1/history')
            probes.append(params)
            return 200, {'records': ring}

        with patch.object(hub, '_query_live', side_effect=query):
            first = hub.get_history(
                'resume', kind='nonlinear', max_points=1, sampling='tail')
            self.assertEqual(first['columns']['step'], [1643])
            self.assertEqual(first['launchStep'] + status['targetSteps'], 5000)
            self.assertTrue(hub.get_history('resume', kind='nonlinear', max_points=1,
                                            sampling='tail', revision=first['revision'])['unchanged'])
            self.assertEqual(len(probes), 1)

            # A resumed process can append to a previous launch's history.
            # Reject the old zero-dt row if process-local sequences disagree.
            self.csv.write_text(
                'step,stage,iteration,status,dt,step_wall,wall\n0,-1,-1,2,0,0,2\n')
            ring[:] = [{'seq': 1, 'values': live}]
            self.assertNotIn('launchStep', hub.get_history('resume'))
            status['launchStep'] = 1642
            summary = hub.summarize_run('resume', status_only=True)
            self.assertEqual(summary['launchStep'], 1642)
            self.assertEqual(summary['targetSteps'], 3358)

    def test_sidebar_status_and_active_history_cursors(self):
        manifest = self.root / 'run-run-manifest.json'
        manifest.write_text(json.dumps({
            'schema': 'dndsr.cauchy.run-output.v1',
            'domains': [{'index': 0, 'history': str(self.csv)}],
        }))
        companion = service.Companion(manifest, 'test-token')
        hub = catalog.RunCatalog(
            registry_dir=self.root / 'registry', state_file=self.root / 'hub.json')
        for rid in ('selected', 'background'):
            hub._upsert_from_control({
                'runId': rid, 'url': f'http://127.0.0.1/{rid}', 'token': 'test-token',
            }, 'registry')
        requests = []

        def query(rec, method, path, params=None, **kwargs):
            requests.append((rec['runId'], path, params))
            if path == '/api/v1/status':
                return 200, {'step': 5}
            return 200, companion.get(path, params or {})

        with patch.object(hub, '_query_live', side_effect=query):
            self.assertEqual([run['step']
                             for run in hub.list_runs(status_only=True)], [5, 5])
            self.assertEqual({(rid, path) for rid, path, _ in requests}, {
                ('selected', '/api/v1/status'), ('background', '/api/v1/status'),
            })
            requests.clear()
            with self.csv.open('a') as f:
                f.write('.5\n3,2,1,.1\n')
            first = hub.get_history(
                'selected', kind='step', sampling='tail', max_points=1)
            self.assertEqual(first['columns']['iteration'], [3])
            self.assertNotIn('cursor', requests[-1][2])
            with self.csv.open('a') as f:
                f.write('4,0,2,.07\n')
            unchanged = hub.get_history('selected', kind='step', sampling='tail',
                                        max_points=1, revision=first['revision'])
            self.assertTrue(unchanged['unchanged'])
            cursor = requests[-1][2]['cursor']
            with self.csv.open('a') as f:
                f.write('5,2,2,.05\n')
            updated = hub.get_history('selected', kind='step', sampling='tail',
                                      max_points=1, revision=first['revision'])
            self.assertEqual(updated['totalRows'], 2)
            self.assertEqual(updated['columns']['iteration'], [5])
            self.assertNotEqual(requests[-1][2]['cursor'], cursor)
            self.assertEqual({rid for rid, _, _ in requests}, {'selected'})


if __name__ == '__main__':
    unittest.main()
