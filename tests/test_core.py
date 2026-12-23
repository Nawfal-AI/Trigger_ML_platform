import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

from trigger import drift, pipeline, quantize
from trigger.registry import Registry
from trigger.serve import Service, make_server


class Core(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.report = pipeline.run(epochs=6, out=cls.dir / "a", registry=cls.dir / "r")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_promoted_and_cpp_bit_exact(self):
        self.assertTrue(self.report["promoted"], self.report["failures"])
        self.assertEqual(self.report["cpp"]["mismatches"], 0)

    def test_fixed_point_saturates_and_truncates(self):
        got = quantize.to_fixed([1e9, -1e9, -0.001], 8, 4)
        self.assertEqual(got.tolist(), [127, -128, -1])

    def test_gate_blocks_bad_model_and_rollback(self):
        reg = Registry(self.dir / "r2")
        good = dict(self.report)
        first = reg.register(self.dir / "a" / "model.npz", good)
        second = reg.register(self.dir / "a" / "model.npz", good)
        self.assertEqual(reg.promote(first), [])
        self.assertEqual(reg.promote(second), [])
        bad = json.loads(json.dumps(good))
        bad["fixed"]["signal_efficiency"] = 0.1
        third = reg.register(self.dir / "a" / "model.npz", bad)
        self.assertTrue(reg.promote(third))
        self.assertEqual(reg.production(), second)
        self.assertEqual(reg.rollback(), first)

    def test_later_run_does_not_change_served_statistics(self):
        stats = self.dir / "r" / "v1" / "stats.npz"
        before = stats.read_bytes()
        pipeline.run(epochs=1, seed=1, out=self.dir / "a", registry=self.dir / "r3")
        self.assertEqual(stats.read_bytes(), before)

    def test_drift_detects_shift(self):
        x = np.random.default_rng(0).normal(size=(4000, 16))
        ref = drift.reference(x[:2000])
        self.assertLess(drift.psi(ref, x[2000:]), 0.1)
        self.assertGreater(drift.psi(ref, x[2000:] + 1), 0.25)

    def test_http(self):
        svc = Service(self.dir / "r")
        server = make_server(svc, port=0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}"
        try:
            body = json.dumps({"features": [[0.0] * 16]}).encode()
            out = json.load(urllib.request.urlopen(url + "/predict", body))
            self.assertEqual(out["version"], "v1")
            with self.assertRaises(urllib.error.HTTPError):
                urllib.request.urlopen(url + "/predict", b'{"features": [[1]]}')
            text = urllib.request.urlopen(url + "/metrics").read().decode()
            self.assertIn("trigger_errors_total 1", text)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
