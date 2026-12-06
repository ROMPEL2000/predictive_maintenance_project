import unittest

import pandas as pd

from pdm_model import FEATURES, NUMERIC_FEATURES, TARGET, prepare_features, train_and_split


def fixture():
    data = pd.DataFrame({name: range(100) for name in NUMERIC_FEATURES})
    data["Type"] = ["L", "H"] * 50
    data[TARGET] = [0] * 90 + [1] * 10
    data["TWF"] = data[TARGET]
    return data


class ModelTests(unittest.TestCase):
    def test_stratified_holdout_and_manual_prediction(self):
        data = fixture()
        model, x_test, y_test = train_and_split(data.sample(frac=1, random_state=7))
        self.assertEqual(len(x_test), 20)
        self.assertEqual(y_test.value_counts().to_dict(), {0: 18, 1: 2})
        self.assertEqual(list(model.feature_names_in_), FEATURES)
        row = prepare_features(data.loc[[0], list(reversed(FEATURES))])
        self.assertIn(model.predict(row)[0], [0, 1])
        self.assertAlmostEqual(model.predict_proba(row).sum(), 1)

    def test_rejects_bad_columns_and_values(self):
        for data, message in [
            (fixture().drop(columns="Torque [Nm]"), "Нет обязательных столбцов"),
            (fixture().assign(Type="Q"), "Type"),
            (fixture().assign(**{"Torque [Nm]": float("inf")}), "Torque"),
            (fixture().assign(**{TARGET: 2}), "Machine failure"),
        ]:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    train_and_split(data)

    def test_rejects_single_class_or_insufficient_holdout(self):
        for data in [fixture().assign(**{TARGET: 0}), fixture().iloc[[0, 1, 90, 91]]]:
            with self.assertRaisesRegex(ValueError, "Недостаточно примеров"):
                train_and_split(data)
