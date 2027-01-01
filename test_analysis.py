"""Run after analysis.py with python -m unittest -v."""
import json
import unittest

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

import analysis as hr


class TestSubmission(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = pd.read_csv(hr.SOURCE)
        cls.df = hr.prepare(cls.raw)
        cls.queries = hr.sql_results(cls.df, ":memory:")
        cls.sample = json.loads((hr.ROOT / "prediction.json").read_text("utf-8"))
        cls.metrics = pd.read_csv(hr.ROOT / "metrics.csv", index_col=0)
        # Load only the bundle generated locally by analysis.py.
        cls.bundle = joblib.load(hr.ROOT / "attrition.joblib")

    def test_clean_file(self):
        self.assertEqual(self.raw.shape, (1470, 35))
        self.assertEqual(self.df.shape, (1470, 36))
        self.assertEqual(self.df.isna().sum().sum(), 0)
        self.assertTrue(self.df.EmployeeNumber.is_unique)
        self.assertEqual(self.df.Attrition.eq("Yes").sum(), 237)
        saved = pd.read_csv(hr.ROOT / "employees_clean.csv")
        pd.testing.assert_frame_equal(saved, self.df.astype({k: object for k in hr.BANDS}))
        duplicate = pd.concat([self.raw, self.raw.iloc[[0]]])
        pd.testing.assert_frame_equal(hr.prepare(duplicate), self.df)

    def test_bands_and_target_isolation(self):
        test = pd.DataFrame({"MonthlyIncome": [2999, 3000, 5999, 6000, 9999, 10000]})
        self.assertEqual(hr.engineer(test).IncomeBand.cat.codes.tolist(), [0, 1, 1, 2, 2, 3])
        train, holdout, y, t = hr.split(self.df)
        self.assertEqual((len(train), len(holdout), y.sum(), t.sum()), (1176, 294, 190, 47))
        self.assertTrue(train.index.intersection(holdout.index).empty)
        self.assertFalse(set(train) & {"Attrition", "EmployeeNumber", "Gender",
                                      "Age", "AgeBand", "MaritalStatus"})
        pre = self.bundle["pipeline"]["preprocess"]
        np.testing.assert_allclose(pre.named_transformers_["num"]["scale"].mean_,
                                   train[hr.NUM].mean().values)

    def test_sql_aggregates(self):
        q, df = self.queries, self.df
        self.assertEqual(len(q), 10)
        self.assertEqual(q["Q01"].iat[0, 0], len(df))
        dept = df.groupby("Department")
        self.assertEqual(q["Q02"].set_index("Department").employees.to_dict(),
                         dept.size().to_dict())
        self.assertEqual(q["Q03"].set_index("Department").mean_monthly_income.to_dict(),
                         dept.MonthlyIncome.mean().round(2).to_dict())
        self.assertEqual(q["Q04"].iat[0, 0], df.MonthlyIncome.drop_duplicates().nlargest(2).min())
        self.assertEqual(q["Q05"].EmployeeNumber.tolist(),
                         df.nlargest(5, "MonthlyIncome").EmployeeNumber.tolist())
        rates = hr.group_rates(df, "Department").rate
        self.assertEqual(q["Q06"].set_index("Department").attrition_pct.to_dict(),
                         (100 * rates).round(2).to_dict())
        self.assertEqual(q["Q09"].Department.iat[0], rates.idxmax())
        self.assertEqual(q["Q08"].set_index("JobRole").mean_experience_years.to_dict(),
                         df.groupby("JobRole").TotalWorkingYears.mean().round(2).to_dict())

    def test_sql_lists_and_exports(self):
        q, df = self.queries, self.df
        self.assertEqual(set(q["Q07"].EmployeeNumber),
                         set(df.loc[df.OverTime == "Yes", "EmployeeNumber"]))
        self.assertEqual(set(q["Q10"].EmployeeNumber),
                         set(df.loc[df.YearsSinceLastPromotion >= 3, "EmployeeNumber"]))
        with pd.ExcelFile(hr.ROOT / "results.xlsx") as book:
            for key, result in q.items():
                pd.testing.assert_frame_equal(book.parse(key), result, check_dtype=False)

    def test_held_out_metrics(self):
        _, x, _, y = hr.split(self.df)
        result = self.metrics.loc[self.bundle["selected"]]
        prob = self.bundle["pipeline"].predict_proba(x)[:, 1]
        pred = prob >= self.bundle["threshold"]
        np.testing.assert_array_equal(confusion_matrix(y, pred).ravel(),
                                      result[["TN", "FP", "FN", "TP"]].to_numpy())
        self.assertAlmostEqual(roc_auc_score(y, prob), result.ROC_AUC, places=7)
        self.assertTrue((self.metrics[["TN", "FP", "FN", "TP"]].sum(axis=1) == len(x)).all())

    def test_example_round_trip(self):
        s = self.sample
        record = pd.DataFrame([s["used"]])
        lower, upper = s["training_income_range"]
        self.assertTrue(lower <= record.MonthlyIncome.iat[0] <= upper)
        prob = self.bundle["pipeline"].predict_proba(record)[0, 1]
        self.assertAlmostEqual(prob, s["probability"], places=10)
        self.assertEqual(s["predicted_attrition"], "Yes" if prob >= s["threshold"] else "No")
        if "contributions_log_odds" in s:
            logit = s["mean_training_log_odds"] + sum(s["contributions_log_odds"].values())
            self.assertAlmostEqual(1 / (1 + np.exp(-logit)), prob, places=10)


if __name__ == "__main__":
    unittest.main()
