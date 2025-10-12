"""
Regression models for Smart Product Pricing Challenge
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb
import logging
from typing import Optional, Dict, Any
import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
from models.base_model import BaseModel

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LinearRegressionModel(BaseModel):
    """Linear Regression Model"""
    
    def __init__(self, regularization: str = 'ridge', alpha: float = 1.0):
        super().__init__(f"LinearRegression_{regularization}")
        
        if regularization == 'ridge':
            self.model = Ridge(alpha=alpha, random_state=42)
        elif regularization == 'lasso':
            self.model = Lasso(alpha=alpha, random_state=42)
        elif regularization == 'elastic':
            self.model = ElasticNet(alpha=alpha, random_state=42)
        else:
            self.model = LinearRegression()
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        """Train the linear regression model"""
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Store feature importance (coefficients)
        if hasattr(self.model, 'coef_'):
            self.feature_importance = np.abs(self.model.coef_)
        
        logger.info(f"{self.model_name} training completed")
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        return self.model.predict(X_test)

class RandomForestModel(BaseModel):
    """Random Forest Regression Model"""
    
    def __init__(self, n_estimators: int = 100, max_depth: Optional[int] = None,
                 min_samples_split: int = 2, min_samples_leaf: int = 1):
        super().__init__("RandomForest")
        
        self.model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=42,
            n_jobs=-1
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        """Train the random forest model"""
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Store feature importance
        self.feature_importance = self.model.feature_importances_
        
        logger.info(f"{self.model_name} training completed")
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        return self.model.predict(X_test)

class XGBoostModel(BaseModel):
    """XGBoost Regression Model"""
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 6,
                 learning_rate: float = 0.1, subsample: float = 1.0):
        super().__init__("XGBoost")
        
        self.model = xgb.XGBRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            random_state=42,
            n_jobs=-1
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        """Train the XGBoost model"""
        eval_set = [(X_train, y_train)]
        if X_val is not None and y_val is not None:
            eval_set.append((X_val, y_val))
        
        self.model.fit(
            X_train, y_train,
            eval_set=eval_set,
            verbose=False
        )
        
        self.is_trained = True
        
        # Store feature importance
        self.feature_importance = self.model.feature_importances_
        
        logger.info(f"{self.model_name} training completed")
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        return self.model.predict(X_test)

class LightGBMModel(BaseModel):
    """LightGBM Regression Model"""
    
    def __init__(self, n_estimators: int = 100, max_depth: int = -1,
                 learning_rate: float = 0.1, num_leaves: int = 31):
        super().__init__("LightGBM")
        
        self.model = lgb.LGBMRegressor(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        """Train the LightGBM model"""        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        # Store feature importance
        self.feature_importance = self.model.feature_importances_
        
        logger.info(f"{self.model_name} training completed")
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Make predictions"""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        return self.model.predict(X_test)

# Legacy class for backward compatibility
class RegressionModels:
    """Legacy regression model class"""
    
    def __init__(self, model_type='linear'):
        if model_type == 'linear':
            self.model = LinearRegression()
        elif model_type == 'random_forest':
            self.model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            raise ValueError("Unsupported model type. Choose 'linear' or 'random_forest'.")

    def train(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    def evaluate(self, X, y):
        predictions = self.predict(X)
        mse = mean_squared_error(y, predictions)
        return mse

def load_data(file_path):
    data = pd.read_csv(file_path)
    return data

def prepare_data(data, target_column):
    X = data.drop(columns=[target_column])
    y = data[target_column]
    return train_test_split(X, y, test_size=0.2, random_state=42)