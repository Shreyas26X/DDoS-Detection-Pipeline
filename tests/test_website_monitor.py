"""Tests for the realtime status-classification logic (no network/sniffing
involved -- these exercise classify_status and classify_ip directly)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def _write_fake_bundle(path: Path) -> None:
    features = ["packet_rate", "syn_ratio"]
    X = np.array([[1, 0.1], [50, 0.9], [2, 0.05], [60, 0.95]])
    y = np.array([0, 1, 0, 1])
    scaler = MinMaxScaler().fit(X)
    le = LabelEncoder().fit(["BENIGN", "Syn"])
    model = LogisticRegression().fit(scaler.transform(X), y)
    joblib.dump(
        {"model": model, "scaler": scaler, "features": features,
         "label_encoder": le, "imputer": None, "model_name": "test"},
        path,
    )


class WebsiteMonitorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # website_monitor loads outputs/inference_bundle.pkl at import time,
        # so a valid bundle must exist before we can import it.
        outputs = Path(__file__).resolve().parent.parent / "outputs"
        outputs.mkdir(exist_ok=True)
        cls.bundle_path = outputs / "inference_bundle.pkl"
        cls._bundle_existed = cls.bundle_path.exists()
        if not cls._bundle_existed:
            _write_fake_bundle(cls.bundle_path)

        import website_monitor  # noqa: E402  (import must happen after bundle exists)
        cls.wm = website_monitor

    @classmethod
    def tearDownClass(cls):
        if not cls._bundle_existed and cls.bundle_path.exists():
            cls.bundle_path.unlink()

    def test_importing_does_not_start_sniffing_or_server(self):
        # Regression test: website_monitor used to call start_demo_server()
        # and start_sniffer() at module import time (sniff() blocks
        # forever), which meant merely importing the file hung the process.
        # setUpClass already imported it above; reaching this line at all
        # proves the import returned control to the caller.
        self.assertTrue(hasattr(self.wm, "classify_status"))

    def test_trusted_ip_is_not_fully_exempt_from_detection(self):
        # Regression test: a spoofed source IP in a "trusted" cloud prefix
        # used to bypass detection completely regardless of confidence.
        # It should still be flagged when the model is highly confident.
        trusted_ip_type = self.wm.classify_ip("13.1.2.3")
        self.assertIn(trusted_ip_type, self.wm.TRUSTED_PROVIDERS)
        status = self.wm.classify_status("Syn", 0.95, trusted_ip_type)
        self.assertEqual(status, "ATTACK")

    def test_trusted_ip_has_a_higher_bar_than_normal_ip(self):
        trusted_ip_type = self.wm.classify_ip("13.1.2.3")
        normal_ip_type = self.wm.classify_ip("8.8.8.8")
        # Same borderline confidence: a normal IP is flagged, a trusted one
        # (legitimately burstier traffic) is given more benefit of the doubt.
        conf = self.wm.ATTACK_CONFIDENCE_THRESHOLD + 0.05
        self.assertEqual(self.wm.classify_status("Syn", conf, normal_ip_type), "ATTACK")
        self.assertEqual(self.wm.classify_status("Syn", conf, trusted_ip_type), "NORMAL")

    def test_benign_prediction_is_always_normal(self):
        self.assertEqual(self.wm.classify_status("BENIGN", 0.99, "Unknown"), "NORMAL")

    def test_low_confidence_attack_prediction_is_not_flagged(self):
        status = self.wm.classify_status("Syn", 0.1, "Unknown")
        self.assertEqual(status, "NORMAL")

    def test_sniffer_failure_does_not_crash_the_process(self):
        # Regression test: start_sniffer() used to let sniff()'s exception
        # propagate uncaught, which killed the whole process -- including
        # the demo server's daemon thread -- whenever live capture couldn't
        # start (e.g. no admin/root rights, or no Npcap on Windows).
        result = self.wm.start_sniffer()
        self.assertFalse(result)  # sniffing can't work in this test environment

    def test_demo_token_is_enforced(self):
        import http.client
        self.wm.start_demo_server()
        import time
        time.sleep(0.3)
        conn = http.client.HTTPConnection("127.0.0.1", 9999, timeout=2)
        conn.request("POST", "/inject_attack", body="{}", headers={"Content-Length": "2"})
        resp = conn.getresponse()
        self.assertEqual(resp.status, 401)


if __name__ == "__main__":
    unittest.main()
