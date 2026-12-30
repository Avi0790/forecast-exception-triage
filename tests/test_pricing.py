"""One forecast row per SKU, even when a price file is supplied."""
import unittest

import pandas as pd

import triage as t


class PricingTests(unittest.TestCase):
    def setUp(self):
        self.sales = pd.DataFrame([
            ["2026-01-03", sku, sku, "Tools", 10, 20, 50, 0]
            for sku in ["A", "B"]
        ], columns=t.REQUIRED_COLUMNS)
        self.prices = pd.DataFrame([["A", 12, 8], ["B", 20, 10]], columns=t.MASTER_COLUMNS)

    def test_duplicate_prices_fail_before_exposure_is_summed(self):
        duplicate = pd.concat([self.prices, self.prices.iloc[:1]])
        with self.assertRaisesRegex(t.DataError, "duplicate"):
            t.run_pipeline_frames(self.sales, duplicate)

    def test_missing_match_preserves_units_and_flags_unknown_exposure(self):
        m, _, _, warnings = t.run_pipeline_frames(self.sales, self.prices.iloc[:1])
        self.assertEqual(len(m), 2)
        self.assertEqual(m.total_actual_units.sum(), 40)
        self.assertEqual(m.set_index("sku").loc["B", "priority"], "Unpriced")
        self.assertIn("B", warnings[0])

    def test_independent_margin_and_row_count(self):
        m, _, _, warnings = t.run_pipeline_frames(self.sales, self.prices)
        self.assertFalse(warnings)
        self.assertTrue(m.sku.is_unique)
        self.assertEqual(m.exposure_usd.sum(), 10 * (12 - 8) + 10 * (20 - 10))

    def test_unsupported_prices(self):
        for value in [None, float("inf"), -1, "unknown", 7]:
            with self.subTest(value=value), self.assertRaises(t.DataError):
                t.check_input(self.sales, self.prices.assign(unit_price_usd=value))

    def test_conflicting_descriptions_cannot_split_a_sku(self):
        changed = self.sales.assign(week_ending="2026-01-10", description="Changed")
        with self.assertRaisesRegex(t.DataError, "description"):
            t.run_pipeline_frames(pd.concat([self.sales, changed]), self.prices)

    def test_numeric_skus_without_prices(self):
        sales = self.sales.assign(sku=[101, 202])
        prices = self.prices.assign(sku=[101, 303])
        self.assertIn("202", t.check_input(sales, prices)[0])

    def test_extra_master_columns_cannot_replace_metrics(self):
        m, *_ = t.run_pipeline_frames(self.sales, self.prices.assign(total_actual_units=999))
        self.assertEqual(m.total_actual_units.sum(), 40)
