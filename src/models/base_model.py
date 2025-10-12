"""
Base model class for Smart Product Pricing Challenge
"""
from abc import ABC, abstractmethod
import numpy as np
import pandas as pd
import logging
from typing import Any, Optional, Dict
import joblib
import os

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BaseModel(ABC):
    """Abstract base model class for price prediction"""
    
    def __init__(self, model_name: str = "BaseModel"):
        self.model = None
        self.model_name = model_name
        self.is_trained = False
        self.feature_importance = None
        self.training_history = {}
        
    @abstractmethod
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        """Train the model"""
        pass
    
    @abstractmethod
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Make predictions"""
        pass
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance"""
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        predictions = self.predict(X_test)
        
        # Calculate basic metrics
        mae = np.mean(np.abs(y_test - predictions))
        rmse = np.sqrt(np.mean((y_test - predictions) ** 2))
        mape = np.mean(np.abs((y_test - predictions) / y_test)) * 100
        
        # Calculate SMAPE
        smape = np.mean(2 * np.abs(y_test - predictions) / (np.abs(y_test) + np.abs(predictions))) * 100
        
        metrics = {
            'smape': smape,
            'mae': mae,
            'rmse': rmse,
            'mape': mape
        }
        
        logger.info(f"{self.model_name} Evaluation - SMAPE: {smape:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}")
        
        return metrics
    
    def save(self, filepath: str):
        """Save the model"""
        if not self.is_trained:
            logger.warning("Saving an untrained model")
        
        model_data = {
            'model': self.model,
            'model_name': self.model_name,
            'is_trained': self.is_trained,
            'feature_importance': self.feature_importance,
            'training_history': self.training_history
        }
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        joblib.dump(model_data, filepath)
        logger.info(f"{self.model_name} saved to {filepath}")
    
    def load(self, filepath: str):
        """Load the model"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.model_name = model_data.get('model_name', 'LoadedModel')
        self.is_trained = model_data.get('is_trained', True)
        self.feature_importance = model_data.get('feature_importance')
        self.training_history = model_data.get('training_history', {})
        
        logger.info(f"{self.model_name} loaded from {filepath}")
    
    def get_feature_importance(self) -> Optional[np.ndarray]:
        """Get feature importance if available"""
        return self.feature_importance

class ModelEnsemble:
    """Ensemble of multiple models for better prediction"""
    
    def __init__(self, models: list, weights: Optional[list] = None):
        self.models = models
        self.weights = weights if weights else [1.0] * len(models)
        self.is_trained = False
        
    def train(self, X_train: np.ndarray, y_train: np.ndarray, 
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        """Train all models in the ensemble"""
        for model in self.models:
            logger.info(f"Training {model.model_name}")
            model.train(X_train, y_train, X_val, y_val)
        
        self.is_trained = True
        logger.info("Ensemble training completed")
    
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """Make ensemble predictions"""
        if not self.is_trained:
            raise ValueError("Ensemble must be trained before prediction")
        
        predictions = []
        for model, weight in zip(self.models, self.weights):
            pred = model.predict(X_test)
            predictions.append(pred * weight)
        
        # Weighted average of predictions
        ensemble_pred = np.sum(predictions, axis=0) / np.sum(self.weights)
        
        return ensemble_pred
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate ensemble performance"""
        ensemble_pred = self.predict(X_test)
        
        # Evaluate ensemble - calculate SMAPE
        ensemble_smape = np.mean(2 * np.abs(y_test - ensemble_pred) / (np.abs(y_test) + np.abs(ensemble_pred))) * 100
        ensemble_mae = np.mean(np.abs(y_test - ensemble_pred))
        ensemble_rmse = np.sqrt(np.mean((y_test - ensemble_pred) ** 2))
        
        ensemble_metrics = {
            'smape': ensemble_smape,
            'mae': ensemble_mae,
            'rmse': ensemble_rmse
        }
        
        # Evaluate individual models
        individual_metrics = {}
        for model in self.models:
            individual_metrics[model.model_name] = model.evaluate(X_test, y_test)
        
        results = {
            'ensemble': ensemble_metrics,
            'individual': individual_metrics
        }
        
        logger.info(f"Ensemble SMAPE: {ensemble_smape:.4f}")
        
        return results