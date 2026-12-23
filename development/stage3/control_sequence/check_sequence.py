"""Exercise queue order and fail-closed guards with API doubles, never fits."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import continue_controls as c


class SequenceChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        base = Path(self.temp.name)
        self.patches = []
        for name, path in {'STAGE3': base / 'stage3', 'RESEARCH': base,
                           'ALIGNED': base / 'aligned', 'HURDLE': base / 'hurdle',
                           'WORK': base / 'work'}.items():
            path.mkdir(parents=True, exist_ok=True)
            p = patch.object(c, name, path)
            p.start()
            self.addCleanup(p.stop)
        self.main_events = c.STAGE3 / 'forward_validation_runner/runs/run_v1/continuation_supervisor_v1/events.jsonl'
        self.external_events = c.RESEARCH / 'external_candidates/cu_bems/external_supervision_v1/events.jsonl'
        self.states('STOPPED_SCIENTIFIC_GATE', 'COMPLETE_EXTERNAL_REPLICATION')
        self.snapshot = base / 'snapshot.json'
        c.write(self.snapshot, {'status': 'FROZEN_FIXED_CONTROLS_SOURCE_ONLY_NOT_STARTED', 'sources': {}})
        for path in (c.STAGE3 / 'capacity_search_output_audit/audit_v1/audit.json',
                     c.STAGE3 / 'capacity_search/run_v1/manifest.json', c.ALIGNED / 'audit_ablation.py'):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('{}', encoding='utf-8')
        self.calls = []

    def states(self, main, external):
        for path, value in ((self.main_events, main), (self.external_events, external)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({'state': value}) + '\n', encoding='utf-8')

    def fake_command(self, name, args, timeout):
        self.calls.append(name)
        if name == 'aligned_fit':
            path, value = c.ALIGNED / 'run_v1/manifest.json', {
                'status': 'COMPLETED_FIXED_ABLATION_PENDING_INDEPENDENT_OUTPUT_AUDIT',
                'new_model_fits': 4, 'completed_meters': [0, 1, 2, 3]}
        elif name == 'aligned_audit':
            path, value = c.ALIGNED / 'audit_v1/audit.json', {'status': 'PASS_COMPLETED_FIXED_ALIGNED37_OUTPUT_AUDIT'}
        elif name == 'hurdle_backend_smoke':
            path, value = c.HURDLE / 'backend_smoke_v1/receipt.json', {
                'status': 'PASS_FOUR_REAL_SYNTHETIC_HURDLE_BACKEND_FITS', 'real_fits': 4}
        elif name == 'hurdle_predictions':
            path, value = c.HURDLE / 'runs/run_v1/completion.json', {'synthetic_double': True}
        elif name == 'hurdle_scoring':
            path, value = c.HURDLE / 'scoring_v1/scoring_receipt.json', {
                'status': 'PASS_COMPLETED_MATCHED_HURDLE_DEVELOPMENT_SCORING'}
        else:
            raise AssertionError(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        c.write(path, value)

    def execute(self, command=None, sources=None):
        with patch.object(c, 'source_files', return_value={} if sources is None else sources), \
             patch.object(c, 'fit_lane_empty') as lane, \
             patch.object(c, 'command', side_effect=command or self.fake_command), \
             contextlib.redirect_stdout(io.StringIO()):
            c.run(self.snapshot, c.sha(self.snapshot))
            return lane.call_count

    def test_order_and_negative_scientific_result_not_execution_failure(self):
        self.assertEqual(self.execute(), 2)
        self.assertEqual(self.calls, ['aligned_fit', 'aligned_audit', 'hurdle_backend_smoke',
                                     'hurdle_predictions', 'hurdle_scoring'])
        final = json.loads((c.WORK / 'events.jsonl').read_text().splitlines()[-1])
        self.assertEqual(final['state'], 'COMPLETE_FIXED_DEVELOPMENT_CONTROLS')

    def test_live_or_failed_predecessor_prevents_commands(self):
        for state in ('WAITING_FOR_FORWARD_SUPERVISOR', 'RUNNING_COMMAND', 'FAILED_NO_AUTOMATIC_RESTART'):
            self.states('COMPLETE_ADMITTED_FORWARD_SEQUENCE', state)
            with self.assertRaisesRegex(ValueError, 'External sequence not complete'):
                self.execute()
        self.assertFalse(self.calls)
        self.assertFalse((c.WORK / 'execution_started.json').exists())

    def test_changed_source_prevents_commands(self):
        with self.assertRaisesRegex(ValueError, 'source or backend changed'):
            self.execute(sources={'changed.py': 'different'})
        self.assertFalse(self.calls)
        self.assertFalse((c.WORK / 'execution_started.json').exists())

    def test_failed_audit_prevents_hurdle(self):
        def command(name, args, timeout):
            if name == 'aligned_audit':
                raise RuntimeError('Synthetic independent audit failure')
            self.fake_command(name, args, timeout)
        with self.assertRaisesRegex(RuntimeError, 'audit failure'):
            self.execute(command)
        self.assertEqual(self.calls, ['aligned_fit'])

    def test_failed_smoke_prevents_full_hurdle(self):
        def command(name, args, timeout):
            if name == 'hurdle_backend_smoke':
                raise RuntimeError('Synthetic backend smoke failure')
            self.fake_command(name, args, timeout)
        with self.assertRaisesRegex(RuntimeError, 'smoke failure'):
            self.execute(command)
        self.assertEqual(self.calls, ['aligned_fit', 'aligned_audit'])

    def test_existing_run_never_restarts(self):
        c.write(c.WORK / 'execution_started.json', {})
        with self.assertRaisesRegex(ValueError, 'already started'):
            self.execute()
        self.assertFalse(self.calls)

    def test_busy_lane_stops_before_admission(self):
        with patch.object(c, 'fit_lane_empty', side_effect=ValueError('Fit lane busy')), \
             patch.object(c, 'command') as command:
            with self.assertRaisesRegex(ValueError, 'busy'):
                c.run(self.snapshot, c.sha(self.snapshot))
            command.assert_not_called()
        self.assertFalse((c.WORK / 'execution_started.json').exists())


if __name__ == '__main__':
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SequenceChecks))
    report = {'status': 'PASS_API_DOUBLE_CONTROL_SEQUENCE_CHECKS' if result.wasSuccessful() else 'FAIL',
              'tests': result.testsRun, 'real_fits': 0, 'project_energy_labels_read': False,
              'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                 (Path(__file__), Path(c.__file__))}}
    print(json.dumps(report))
    if result.wasSuccessful():
        with Path(__file__).with_name('sequence_checks_v1.json').open('x', encoding='utf-8') as stream:
            json.dump(report, stream, indent=2)
    raise SystemExit(0 if result.wasSuccessful() else 1)
