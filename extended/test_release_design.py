import unittest
from collections import Counter

from extended import dual_case, long_case, pickup_case, transfer_case, visual_case
from extended.expansion_batch import catalog
from spatial.protocol import design


class ReleasedDesign(unittest.TestCase):
    def test_spatial_counts_and_unique_keys(self):
        specs = list(design())
        self.assertEqual(len({s["key"] for s in specs}), 240)
        self.assertEqual(Counter(s["item"] for s in specs), {"3.1": 120, "3.2": 24, "3.3": 48, "3.4": 48})

    def test_base_and_expansion_total_fifty_per_dimension(self):
        base_modules = {"long": [long_case, pickup_case], "visual": [visual_case], "dual": [dual_case, transfer_case]}
        for family, modules in base_modules.items():
            with self.subTest(family=family):
                _, extra = catalog(family)
                base = {f"{family}--{variant}--{layout}" for module in modules for variant in module.VARIANTS
                        for layout in range(8)}
                keys = [row["id"] for row in extra]
                self.assertEqual(len(keys), len(set(keys)))
                self.assertEqual(len(base.union(keys)), 50)
