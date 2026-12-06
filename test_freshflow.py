from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).resolve().parent / "freshflow_sales.csv"
os.chdir(DATA_PATH.parent)

from freshflow_analysis import (
    COL_IDX,
    audit_and_clean,
    compute_metrics,
    load_csv_via_csv_and_numpy,
    run_all,
    verify_pipeline_and_hand_calculations,
)


class TestFreshFlowNumPyPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _, cls.raw = load_csv_via_csv_and_numpy(str(DATA_PATH))
        cls.results = run_all(write_csv_outputs=False)

    def test_only_csv_and_numpy_imported(self) -> None:
        src = (Path(__file__).resolve().parent / "freshflow_analysis.py").read_text(encoding="utf-8")
        import_lines = [
            line.strip()
            for line in src.splitlines()
            if line.strip().startswith("import ") or line.strip().startswith("from ")
        ]
        self.assertEqual(import_lines, ["import numpy as np", "import csv"])

    def test_loader_shape_and_dtype(self) -> None:
        self.assertEqual(self.raw.shape, (5000, 12))
        self.assertEqual(self.raw.ndim, 2)
        self.assertEqual(self.raw.dtype, np.float64)

    def test_single_row_remains_2d_and_blank_is_nan(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "single.csv"
            p.write_text(
                "transaction_id,day_index,outlet_id,product_code,category_code,"
                "quantity,unit_price,unit_cost,discount_rate,stock_before_units,"
                "payment_code,customer_rating\n"
                "100001,1,1,1,1,2,90.0,38.0,0.10,50,2,\n",
                encoding="utf-8",
            )
            _, arr = load_csv_via_csv_and_numpy(str(p))
            self.assertEqual(arr.shape, (1, 12))
            self.assertEqual(arr.ndim, 2)
            self.assertTrue(np.isnan(arr[0, COL_IDX["customer_rating"]]))

    def test_invalid_shape_raises_value_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "bad_shape.csv"
            p.write_text("a,b,c\n1,2,3\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_csv_via_csv_and_numpy(str(p))

    def test_nan_and_zero_denominator_guards(self) -> None:
        synth = np.array(
            [
                [1, 1, 1, 1, 1, 2, 100.0, 40.0, 0.10, 10, 1, 5.0],
                [2, 1, 1, 1, 1, 2, np.nan, 40.0, 0.10, 10, 1, 4.0],
                [3, 1, 1, 1, 1, 2, 100.0, 40.0, 1.00, 10, 1, 4.0],
            ],
            dtype=np.float64,
        )
        valid_mask = np.array([True, False, True], dtype=bool)
        m = compute_metrics(synth, valid_mask)
        self.assertAlmostEqual(m["net_revenue"][0], 180.0)
        self.assertAlmostEqual(m["gross_profit"][0], 100.0)
        self.assertAlmostEqual(m["gross_margin_pct"][0], 100.0 / 180.0 * 100.0)
        self.assertTrue(np.isnan(m["net_revenue"][1]))
        self.assertTrue(np.isnan(m["gross_profit"][1]))
        self.assertEqual(m["net_revenue"][2], 0.0)
        self.assertTrue(np.isnan(m["gross_margin_pct"][2]))

    def test_audit_rule_counts_match_specification(self) -> None:
        rc = self.results["audit_summary"]["rule_counts"]
        self.assertEqual(rc["missing_unit_price"], 4)
        self.assertEqual(rc["missing_unit_cost"], 4)
        self.assertEqual(rc["missing_customer_rating"], 20)
        self.assertEqual(rc["unique_duplicate_id_collisions"], 5)
        self.assertEqual(rc["duplicate_transaction_id_rows"], 10)
        self.assertEqual(rc["zero_or_negative_quantity"], 4)
        self.assertEqual(rc["negative_or_zero_unit_price"], 2)
        self.assertEqual(rc["negative_unit_cost"], 2)
        self.assertEqual(rc["discount_rate_above_1_or_below_0"], 2)
        self.assertEqual(rc["invalid_customer_rating"], 3)
        self.assertEqual(rc["inconsistent_product_category"], 4)
        self.assertEqual(rc["unknown_outlet_code"], 2)
        self.assertEqual(rc["unusually_high_valid_price"], 3)
        self.assertEqual(rc["unusually_high_valid_discount"], 5)
        self.assertEqual(rc["zero_stock_before_transaction"], 5)
        self.assertEqual(rc["retained_valid_financial"], 4966)

    def test_hand_calculated_rows_match_numpy(self) -> None:
        audit = audit_and_clean(self.raw)
        metrics = compute_metrics(self.raw, audit["valid_financial_mask"])
        checks = verify_pipeline_and_hand_calculations(self.raw, metrics, audit)
        self.assertGreaterEqual(len(checks["hand_checks"]), 5)

    def test_aggregate_margin_not_mean_of_tx_margins(self) -> None:
        kpis = self.results["overall_kpis"]
        expected = kpis["total_gross_profit_inr"] / kpis["total_net_revenue_inr"] * 100.0
        self.assertAlmostEqual(kpis["aggregate_gross_margin_pct"], expected, places=2)
        self.assertNotAlmostEqual(
            kpis["aggregate_gross_margin_pct"],
            kpis["unweighted_mean_tx_margin_pct"],
            places=2,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
