import unittest

from statevalue.policies.baselines import (adaptive_ttl_s, coverage_quantile, fit_adaptive_ttls,
                                           fit_mean_waits, quantile)


def rows():
    fast = [dict(session_id=f"s{i % 3}", tool_type="fast", gap_s=float(g)) for i, g in enumerate(range(1, 21))]
    slow = [dict(session_id=f"s{i % 3}", tool_type="slow", gap_s=float(10 * g)) for i, g in enumerate(range(1, 21))]
    sparse = [dict(session_id="s0", tool_type="rare", gap_s=500.0)]
    return fast + slow + sparse


class AdaptiveTtlTest(unittest.TestCase):
    def test_quantile_interpolates_like_numpy(self):
        self.assertEqual(quantile([4, 1, 3, 2], 0.0), 1)
        self.assertEqual(quantile([4, 1, 3, 2], 1.0), 4)
        self.assertAlmostEqual(quantile([1, 2, 3, 4], 0.5), 2.5)
        self.assertAlmostEqual(quantile([1, 2, 3, 4], 0.9), 3.7)
        with self.assertRaises(ValueError):
            quantile([], 0.5)
        with self.assertRaises(ValueError):
            quantile([1], 1.5)

    def test_coverage_counts_gaps_strictly_before_ttl(self):
        self.assertAlmostEqual(coverage_quantile(rows(), 10.0), 9 / 41)

    def test_per_tool_ttls_share_the_mean_duration_fallback_rule(self):
        ttls = fit_adaptive_ttls(rows(), 0.5)
        self.assertEqual(set(ttls["by_tool_s"]), set(fit_mean_waits(rows())["by_tool_s"]))
        self.assertAlmostEqual(ttls["by_tool_s"]["fast"], 10.5)
        self.assertAlmostEqual(ttls["by_tool_s"]["slow"], 105.0)
        self.assertEqual(adaptive_ttl_s(ttls, "rare"), ttls["pooled_s"])
        self.assertEqual(ttls["quantile"], 0.5)


if __name__ == "__main__":
    unittest.main()
