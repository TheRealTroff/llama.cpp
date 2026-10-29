#!/usr/bin/env python3
"""Test failure gates and process-level inference without GPU timing."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("measurement", Path(__file__).with_name("metal-measurement.py"))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def fixture(effect=1):
    arms = [{"kernel": "skinny_window"}]*2
    packets = [dict(order="ABBA"*16, output_flip=i%2, conditioning_pairs=4) for i in range(8)]
    plan = dict(arms=arms, packets=packets, warm_ms=250)
    rows = [dict(kind="pipeline", config=a, execution_width=32) for a in arms]
    rows += [dict(kind="prepared", device="Apple M4 Pro", preflight_checks=4, os="test")]
    end = 0
    for p, packet in enumerate(packets):
        for i, label in enumerate(packet["order"]):
            start = end + 1e-6 if end else 1
            # Large common drift should cancel under paired, balanced sampling.
            duration = 100000*(1+p/4)*(effect if label == "B" else 1)
            new_end = start+duration/1e9
            rows.append(dict(kind="measurement", packet=p, index=i, label=label, slot=p%2,
                             conditioning=i<8, gpu_start=start, gpu_end=new_end, gpu_ns=duration,
                             gap_ns=(start-end)*1e9 if end else 0, logical_dispatches=1))
            end = new_end
    rows += [dict(kind="complete", captured=False, validated_packets=8, warm_gpu_ms=250, measurements=512)]
    return plan, rows


class MeasurementTests(unittest.TestCase):
    def test_known_effect_with_common_drift(self):
        for effect in (1, 1.02, 2):
            plan, rows = fixture(effect)
            result = m.parse_process(plan, rows)
            self.assertAlmostEqual(result["ratio"], effect)
            self.assertAlmostEqual(result["order_contrast"], 1)
            self.assertAlmostEqual(result["slot_contrast"], 1)
            self.assertEqual(result["measurements"], 448)

    def test_no_outlier_trimming(self):
        plan, rows = fixture()
        # Change the final measured observation and maintain timestamp consistency.
        row = rows[-2]
        row["gpu_ns"] *= 100
        row["gpu_end"] = row["gpu_start"] + row["gpu_ns"]/1e9
        self.assertLess(m.parse_process(plan, rows)["ratio"], .9)

    def test_reject_bad_observations(self):
        mutations = [lambda r: r.pop(), lambda r: r.pop(25),
                     lambda r: r[30].update(label="X"),
                     lambda r: r[-1].update(captured=True),
                     lambda r: r[-1].update(validated_packets=7),
                     lambda r: r[2].update(preflight_checks=3),
                     lambda r: r[10].update(gpu_ns=float("nan")),
                     lambda r: r[10].update(logical_dispatches=2),
                     lambda r: r[10].update(gap_ns=-100)]
        for mutate in mutations:
            plan, rows = fixture()
            mutate(rows)
            with self.assertRaises((ValueError, IndexError)):
                m.parse_process(plan, rows)

    def test_reject_consistent_overlap(self):
        plan, rows = fixture()
        row = rows[10]
        row["gpu_start"] -= 1e-5
        row["gpu_end"] -= 1e-5
        row["gap_ns"] -= 10000
        with self.assertRaisesRegex(ValueError, "Overlapping"):
            m.parse_process(plan, rows)

    def test_uncertainty_uses_processes(self):
        self.assertTrue(m.contained(m.interval([1]*8), [.99, 1.01]))
        self.assertTrue(m.contained(m.interval([1.02]*8), [1.015, 1.025]))
        self.assertFalse(m.contained(m.interval([.95, 1.05]*4), [.99, 1.01]))
        with self.assertRaises(ValueError):
            m.interval([1]*448)

    def test_frozen_artifact_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            m.write(path/"protocol.json", dict(method=m.METHOD, processes_per_condition=8, jobs=[], conditions=[]))
            m.write(path/"manifest.json", {"protocol.json": m.sha(path/"protocol.json")})
            m.verify_manifest(path)
            (path/"protocol.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Changed frozen artifact"):
                m.verify_manifest(path)

    def test_comparison_requires_controls_and_guards_bias(self):
        results = [dict(name=name, passed=True, estimate=dict(ci95=bounds)) for name, bounds in
                   [("null-a", [.999, 1.004]), ("null-b", [.998, 1.002]), ("comparison", [.975, .979])]]
        # The unexpanded CI is below .98; the control bias guard prevents promotion.
        self.assertEqual(m.comparison_decision(results)["verdict"], "inconclusive")
        results[-1]["estimate"]["ci95"] = [.95, .96]
        self.assertEqual(m.comparison_decision(results)["verdict"], "faster")
        results[0]["passed"] = False
        self.assertEqual(m.comparison_decision(results)["verdict"], "invalid-controls-or-diagnostics")


if __name__ == "__main__":
    unittest.main()
