import unittest

from app.modules.os_monitor.detector import analyze_host_state


class TestOSMonitor(unittest.TestCase):
    def test_detects_high_risk_when_cpu_and_memory_are_elevated(self):
        signal = analyze_host_state(
            cpu_percent=92.0,
            memory_percent=91.0,
            process_count=400,
            high_incident_count=3,
        )
        self.assertEqual(signal.module, "os_monitor")
        self.assertIn(signal.detector, {"resource_anomaly", "suspicious_host_state"})
        self.assertGreaterEqual(signal.score, 0.7)
        self.assertGreaterEqual(signal.confidence, 0.7)


if __name__ == "__main__":
    unittest.main()
