import unittest

from arthapulse.causal_smc import _causal_fvgs, _causal_swings, _liquidity_pools, _order_blocks
from scripts.evaluate_causal_ablation import _as_of, generate_synthetic_universe

KEYS = ("start_idx", "dir", "top", "bottom", "level", "confirmed_idx", "end_idx")


def _zones(df, fn):
    w = df.reset_index(drop=True)
    if fn is _causal_fvgs:
        return {tuple(z[k] for k in KEYS if k in z) for z in fn(w)}
    sw, conf = _causal_swings(w, 5)
    return {tuple(z[k] for k in KEYS if k in z) for z in fn(w, sw, conf)}


class TestZonesNeverRepaint(unittest.TestCase):
    def test_every_prefix_matches_full_history(self):
        for df in generate_synthetic_universe(6, 200).values():
            for fn in (_causal_fvgs, _order_blocks, _liquidity_pools):
                full = _zones(df, fn)
                self.assertTrue(full)
                for k in range(30, len(df)):
                    self.assertEqual(_zones(df.iloc[:k], fn), _as_of(full, k), (fn.__name__, k))
