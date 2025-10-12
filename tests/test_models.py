import unittest
from src.models.regression_models import LinearRegressionModel, RandomForestModel
from src.models.ensemble_models import BaggingModel, BoostingModel

class TestModels(unittest.TestCase):

    def setUp(self):
        self.linear_model = LinearRegressionModel()
        self.random_forest_model = RandomForestModel()
        self.bagging_model = BaggingModel()
        self.boosting_model = BoostingModel()

    def test_linear_regression_training(self):
        # Assuming we have a method to generate dummy data
        X_train, y_train = self.generate_dummy_data()
        self.linear_model.train(X_train, y_train)
        self.assertIsNotNone(self.linear_model.model)

    def test_random_forest_training(self):
        X_train, y_train = self.generate_dummy_data()
        self.random_forest_model.train(X_train, y_train)
        self.assertIsNotNone(self.random_forest_model.model)

    def test_bagging_model_training(self):
        X_train, y_train = self.generate_dummy_data()
        self.bagging_model.train(X_train, y_train)
        self.assertIsNotNone(self.bagging_model.model)

    def test_boosting_model_training(self):
        X_train, y_train = self.generate_dummy_data()
        self.boosting_model.train(X_train, y_train)
        self.assertIsNotNone(self.boosting_model.model)

    def generate_dummy_data(self):
        import numpy as np
        X = np.random.rand(100, 10)  # 100 samples, 10 features
        y = np.random.rand(100)       # 100 target values
        return X, y

if __name__ == '__main__':
    unittest.main()