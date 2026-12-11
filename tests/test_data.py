import unittest
import pandas as pd
from pathlib import Path

class TestChurnData(unittest.TestCase):
    def test_dataset_schema(self):
        path = Path(__file__).resolve().parents[1] / "data" / "customer_churn.csv"
        df = pd.read_csv(path)
        expected = {"tenure_months", "monthly_charges", "support_tickets_last_3_months",
                    "contract_type", "payment_method", "churn"}
        self.assertTrue(expected.issubset(df.columns))
        self.assertTrue(set(df["churn"].unique()).issubset({"Yes", "No"}))
        self.assertGreater(len(df), 0)

if __name__ == "__main__":
    unittest.main()
