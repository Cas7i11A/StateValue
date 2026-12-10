"""Independent completion evidence and strict GPU/CPU token-source accounting."""
import unittest
from statevalue.cache.cpu_tier import split_cached_tokens, transfer_stats


class CpuTierTest(unittest.TestCase):
    def test_transfer_completion_counts_and_reported_duration(self):
        log = "Stored 4096 tokens in 0.011 seconds\nStored 16 tokens in 0.002 seconds\nRetrieved 2992 tokens in 0.007 seconds\n"
        self.assertEqual(transfer_stats(log), dict(store_tokens=4112, store_server_ms=13,
                                                 restore_tokens=2992, restore_server_ms=7))
        self.assertEqual(transfer_stats("store submitted, not finished")["store_tokens"], 0)

    def test_split_uses_extra_cpu_tokens_not_overlapping_lookup(self):
        transfer = dict(cached_token_stats=dict(num_vllm_cached_tokens=1104,
                                                num_lmcache_cached_tokens=4096,
                                                num_lmcache_extra_cached_tokens=2992))
        self.assertEqual(split_cached_tokens(4096, transfer), (1104, 2992))
        with self.assertRaises(RuntimeError):
            split_cached_tokens(4112, transfer)
        with self.assertRaises(RuntimeError):
            split_cached_tokens(0, None)


if __name__ == "__main__":
    unittest.main()
