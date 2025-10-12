from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.ensemble import BaggingRegressor
from sklearn.metrics import mean_squared_error
import numpy as np

class EnsembleModels:
    def __init__(self, base_model='random_forest', n_estimators=100, random_state=None):
        self.base_model = base_model
        self.n_estimators = n_estimators
        self.random_state = random_state
        
        if self.base_model == 'random_forest':
            self.model = RandomForestRegressor(n_estimators=self.n_estimators, random_state=self.random_state)
        elif self.base_model == 'gradient_boosting':
            self.model = GradientBoostingRegressor(n_estimators=self.n_estimators, random_state=self.random_state)
        elif self.base_model == 'bagging':
            self.model = BaggingRegressor(base_estimator=RandomForestRegressor(), 
                                           n_estimators=self.n_estimators, 
                                           random_state=self.random_state)
        else:
            raise ValueError("Unsupported base model. Choose from 'random_forest', 'gradient_boosting', or 'bagging'.")

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X, y):
        predictions = self.predict(X)
        mse = mean_squared_error(y, predictions)
        return np.sqrt(mse)  # Return RMSE as evaluation metric