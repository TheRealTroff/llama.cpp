#!/usr/bin/env python3
"""Checks for errors that could manufacture a performance conclusion; no GPU required."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('lab', Path(__file__).with_name('prediction-lab.py'))
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)


class PredictionLabTests(unittest.TestCase):
    def setUp(self):
        self.p = lab.read(Path(__file__).with_name('prediction-study.json'))
        self.pipeline = lab.pipeline_for(self.p, 'base')
        self.prefix = ("Device description: Apple M4 Pro\ncompiling pipeline: base = '" + self.p['kernel'] +
                       "', name = '" + self.pipeline + "'\n")

    def test_timing_survives_deallocation_between_label_and_value(self):
        text = self.prefix + 'MUL_MAT(...): ggml_metal_free: deallocating\n 2982 runs - 340.86 us/run - 1.43 GFLOP/run'
        self.assertEqual(lab.parse_micro(text, self.pipeline, 'perf')['us'], 340.86)

    def test_wrong_route_and_multiple_matches_fail(self):
        for text in [self.prefix.replace('_bsp=2', '_bsp=0') + '1 runs - 2 us/run',
                     self.prefix + '1 runs - 2 us/run\n1 runs - 3 us/run']:
            with self.assertRaises(ValueError):
                lab.parse_micro(text, self.pipeline, 'perf')

    def test_skipped_or_failed_correctness_cannot_pass(self):
        for count in ('0/0', '0/1', '1/2', '2/2'):
            with self.assertRaises(ValueError):
                lab.parse_micro(self.prefix + count + ' tests passed', self.pipeline, 'test')
        self.assertEqual(lab.parse_micro(self.prefix + '1/1 tests passed', self.pipeline, 'test')['passed'], 1)

    def test_wrong_hardware_fails(self):
        with self.assertRaises(ValueError):
            lab.parse_micro(self.prefix.replace('Apple M4 Pro', 'Apple M5') + '1 runs - 2 us/run', self.pipeline, 'perf')

    def test_block_uses_processes_not_internal_run_count_as_replicates(self):
        records = [{'arm': a, 'us': u, 'internal_runs': n} for a, u, n in
                   [('base', 100, 10), ('joint', 110, 9999), ('joint', 114, 1), ('base', 102, 20)]]
        b = lab.block_ratios(records, self.p)
        self.assertAlmostEqual(b['ratios']['joint'], 112 / 101)

    def test_drift_stops_scoring(self):
        records = [{'arm': a, 'us': u} for a, u in [('base', 100), ('cached', 90), ('base', 110)]]
        with self.assertRaises(ValueError):
            lab.block_ratios(records, self.p)

    def test_models_make_different_predictions_for_known_example(self):
        b = [{'ratios': {'cached': 0.9, 'padded': 1.3}}]
        ranges = lab.model_ranges(b, 0.03)
        self.assertAlmostEqual(ranges['additive'][0], 1.17)
        self.assertAlmostEqual(ranges['proportional'][1], 1.20)
        self.assertAlmostEqual(ranges['cache_relieves_padding'][1], 1.08)
        self.assertEqual(lab.verdict([1.01, 1.03], ranges['additive']), 'rejected')
        self.assertEqual(lab.verdict([1.01, 1.03], ranges['cache_relieves_padding']), 'compatible')

    def test_overlap_is_inconclusive(self):
        self.assertEqual(lab.verdict([1.1, 1.3], [1.2, 1.4]), 'inconclusive')

    def test_no_effect_does_not_generate_an_interaction_claim(self):
        with self.assertRaises(ValueError):
            lab.model_ranges([{'ratios': {'cached': 0.9, 'padded': 1.01}}], 0.03)

    def make_calibration(self, root):
        lab.save(root / 'protocol.json', self.p)
        folder = root / 'calibration'
        folder.mkdir()
        blocks = []
        for b in range(self.p['blocks']):
            records = []
            for i, (arm, us) in enumerate([('base', 100), ('cached', 90), ('padded', 130), ('base', 100)]):
                log = folder / f'{b}-{i}.log'
                log.write_text(f'{arm} {us}')
                records.append({'arm': arm, 'us': us, 'log': str(log), 'log_sha256': lab.digest(log)})
            blocks.append(lab.block_ratios(records, self.p))
        lab.save(folder / 'complete.json', {'blocks': blocks, 'control_us': 100})

    def test_prediction_seal_rejects_edits_and_second_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_calibration(root)
            lab.freeze(root, self.p)
            lab.load_predictions(root)
            with self.assertRaises(FileExistsError):
                lab.freeze(root, self.p)
            pred = lab.read(root / 'predictions.json')
            pred['models']['additive'] = [0, 10]
            (root / 'predictions.json').write_text(json.dumps(pred))
            with self.assertRaises(ValueError):
                lab.load_predictions(root)

    def test_cannot_freeze_after_holdout_started(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'holdout').mkdir()
            with self.assertRaisesRegex(ValueError, 'retrospective'):
                lab.freeze(root, self.p)

    def test_changed_calibration_logs_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_calibration(root)
            (root / 'calibration/0-1.log').write_text('different data')
            with self.assertRaisesRegex(ValueError, 'log changed'):
                lab.freeze(root, self.p)

    def test_incomplete_calibration_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_calibration(root)
            path = root / 'calibration/complete.json'
            d = lab.read(path)
            d['blocks'].pop()
            path.write_text(json.dumps(d))
            with self.assertRaisesRegex(ValueError, 'Incomplete'):
                lab.freeze(root, self.p)

    def test_wrong_output_arm_cannot_run_in_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_calibration(root)
            lab.freeze(root, self.p)
            p = copy.deepcopy(self.p)
            p['graph']['arms'] = ['cached']
            with self.assertRaisesRegex(ValueError, 'Wrong-output'):
                list(lab.graph_commands(root, p, Path('/unused')))

    def test_group_matching_restores_omitted_unit_dimensions(self):
        short = 'm1 MUL_MAT q4_0_soa 5120,17408,1 5120,8 17408,8'
        self.assertEqual(lab.canonical_member(short), self.p['graph']['target_member'])
        self.assertNotEqual(lab.canonical_member(short.replace('5120,8 ', '5120,4 ')), self.p['graph']['target_member'])

    def graph_fixture(self, root, changed_text=False, untimed=0):
        for step in ('anchor', 'metalgroups'):
            prefix = root / f'fixture-q4-d7-{step}'
            text = 'changed' if changed_text and step == 'metalgroups' else 'same output'
            lab.save(str(prefix) + '.json', {'content': text, 'timings': {
                'predicted_n': 300, 'predicted_per_second': 30, 'draft_n': 700}})
            log = self.prefix + '\n'
            if step == 'metalgroups':
                log += f'ggml_metal_prof_group: total group wall = 40.0 ms, groups = 100, in-node barriers = 0, untimed groups = {untimed}\n'
                log += 'ggml_metal_prof_group: 40.0 100 400.0 gid=abcd n=2\n'
                member = 'ggml_metal_prof_gmember: gid=abcd m1 MUL_MAT q4_0_soa s0=[5120,17408,1] s1=[5120,8] dst=[17408,8]\n'
                log += member * 2
            Path(str(prefix) + '.server.log').write_text(log)

    def test_graph_metrics_match_real_log_shape_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.graph_fixture(root)
            result = lab.graph_metrics(root, 'fixture', self.p, lab.HERE.parent, 'base')
            self.assertEqual(result['target_us'], 400)
            self.assertEqual(result['calls'], 100)
            self.assertEqual(len(result['signatures'][0]), 2)

    def test_graph_rejects_changed_output_and_untimed_groups(self):
        for changed, untimed in [(True, 0), (False, 1)]:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                self.graph_fixture(root, changed, untimed)
                with self.assertRaises(ValueError):
                    lab.graph_metrics(root, 'fixture', self.p, lab.HERE.parent, 'base')


if __name__ == '__main__':
    unittest.main()
