import unittest
import numpy as np
from pipeline import extract_window, grouped_splits, evaluate, windows

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.rate = 160
        self.t = np.arange(640) / self.rate

    def sinus(self, freq):
        return np.tile(20 * np.sin(2 * np.pi * freq * self.t), (3, 1))

    def test_alpha_peak(self):
        features, freq, spectrum = extract_window(self.sinus(10), self.rate)
        self.assertAlmostEqual(freq[np.argmax(spectrum)], 10)
        self.assertGreater(features[1], .99)
        self.assertLess(features[2], .001)

    def test_beta_peak(self):
        features, _, _ = extract_window(self.sinus(20), self.rate)
        self.assertGreater(features[2], .99)
        self.assertLess(features[1], .001)

    def test_quality_gate(self):
        self.assertIsNone(extract_window(np.zeros((3, 640)), self.rate))
        self.assertIsNone(extract_window(self.sinus(10) * 20, self.rate))
        bad = self.sinus(10)
        bad[0, 1] = np.nan
        self.assertIsNone(extract_window(bad, self.rate))
        self.assertIsNone(extract_window(bad[:, :100], self.rate))

    def test_window_count(self):
        data = np.zeros((3, self.rate * 60))
        self.assertEqual(len(list(windows(data, self.rate))), 13)

    def test_no_group_leakage(self):
        g = np.repeat(np.arange(10), 4)
        y = np.tile([0, 0, 1, 1], 10)
        X = np.column_stack([y, np.random.default_rng(42).normal(size=len(y))])
        seen = []
        for train, test in grouped_splits(X, y, g):
            self.assertFalse(set(g[train]) & set(g[test]))
            seen.extend(test.tolist())
        self.assertEqual(sorted(seen), list(range(len(y))))

    def test_evaluation_sanity(self):
        g = np.repeat(np.arange(10), 4)
        y = np.tile([0, 0, 1, 1], 10)
        X = np.column_stack([y, y])
        runs = np.array([f"{s}-{label}" for s, label in zip(g, y)])
        result = evaluate(X, y, g, runs, [0, 1])
        self.assertEqual(result["recording_confusion"], [[10, 0], [0, 10]])

if __name__ == "__main__":
    unittest.main()
