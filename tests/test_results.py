"""Tests for the public data, using only the standard library."""
import unittest
from scripts.summarize import RESULTS, read, compare, render


class TableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = read([RESULTS/"seed_counts.csv", RESULTS/"supplement_counts.csv"])

    def test_every_table_round_trips(self):
        self.assertEqual(len(self.g),307)
        for path,content in render(self.g).items():
            self.assertEqual(content,(RESULTS/path).read_text(encoding="utf-8"))

    def test_paired_inference(self):
        d,lo,hi = compare(self.g,("V15b","M","soft",64),("V15b","M","native",64))
        self.assertAlmostEqual(d,2.0382,places=4)
        self.assertGreater(lo,0.2)
        self.assertGreater(hi,d)

    def test_probe_ranking_and_transfer_are_distinct(self):
        key=("V15b","M","repair",64)
        self.assertTrue(all(r["exact"]==100 for r in self.g[key].values()))
        _,lo,hi = compare(self.g,key,("V15b","M","native",64))
        self.assertGreater(lo,-0.2)
        self.assertLess(hi,0.2)

    def test_same_mask_endpoints(self):
        for a in "BCM":
            self.assertEqual(self.g["V15b",a,"d4",64],self.g["V15b",a,"oracle",64])
