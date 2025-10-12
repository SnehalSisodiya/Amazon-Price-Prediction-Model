"""
Evaluation metrics for Smart Product Pricing Challenge
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error as sklearn_mse, mean_absolute_error as sklearn_mae, r2_score as sklearn_r2
from sklearn.model_selection import cross_val_score
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from typing import Dict, List, Tuple, Any, Optional

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def calculate_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Symmetric Mean Absolute Percentage Error (SMAPE)
    
    SMAPE = (1/n) * Σ |predicted_price - actual_price| / ((|actual_price| + |predicted_price|)/2)
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        SMAPE score as percentage (0-200%)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    numerator = np.abs(y_true - y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    
    # Avoid division by zero
    mask = denominator != 0
    if np.sum(mask) == 0:
        return 0.0
    
    smape = np.mean(numerator[mask] / denominator[mask]) * 100
    
    return smape

def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Mean Absolute Percentage Error"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    mask = y_true != 0
    if np.sum(mask) == 0:
        return 0.0
    
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    return mape

def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate all relevant metrics"""
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    metrics = {
        'smape': calculate_smape(y_true, y_pred),
        'mape': calculate_mape(y_true, y_pred),
        'mae': sklearn_mae(y_true, y_pred),
        'rmse': np.sqrt(sklearn_mse(y_true, y_pred)),
        'r2': sklearn_r2(y_true, y_pred),
        'median_ae': np.median(np.abs(y_true - y_pred))
    }
    
    return metrics

def evaluate_model_performance(model, X_test: np.ndarray, y_test: np.ndarray,
                             model_name: str = "Model") -> Dict[str, float]:
    """Comprehensive model evaluation"""
    predictions = model.predict(X_test)
    metrics = calculate_all_metrics(y_test, predictions)
    
    logger.info(f"{model_name} Performance:")
    logger.info(f"  SMAPE: {metrics['smape']:.4f}%")
    logger.info(f"  RMSE: {metrics['rmse']:.4f}")
    logger.info(f"  MAE: {metrics['mae']:.4f}")
    logger.info(f"  R²: {metrics['r2']:.4f}")
    
    return metrics

def compare_models(models: Dict[str, Any], X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    """Compare multiple models performance"""
    results = []
    
    for model_name, model in models.items():
        try:
            predictions = model.predict(X_test)
            metrics = calculate_all_metrics(y_test, predictions)
            metrics['model'] = model_name
            results.append(metrics)
        except Exception as e:
            logger.error(f"Error evaluating {model_name}: {e}")
            continue
    
    comparison_df = pd.DataFrame(results)
    
    # Sort by SMAPE (primary metric)
    if not comparison_df.empty:
        comparison_df = comparison_df.sort_values('smape')
    
    logger.info("Model Comparison Results:")
    if not comparison_df.empty:
        print(comparison_df[['model', 'smape', 'rmse', 'mae', 'r2']].to_string(index=False))
    
    return comparison_df

class ModelValidator:
    """Cross-validation and model validation utilities"""
    
    def __init__(self, cv_folds: int = 5):
        self.cv_folds = cv_folds
        self.validation_results = {}
    
    def cross_validate_model(self, model, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        """Perform cross-validation with SMAPE scoring"""
        from sklearn.model_selection import KFold
        from sklearn.base import clone
        
        kfold = KFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        
        cv_scores = []
        
        for fold, (train_idx, val_idx) in enumerate(kfold.split(X)):
            X_train_fold, X_val_fold = X[train_idx], X[val_idx]
            y_train_fold, y_val_fold = y[train_idx], y[val_idx]
            
            # Clone and train model
            model_fold = clone(model)
            model_fold.fit(X_train_fold, y_train_fold)
            
            # Predict and calculate SMAPE
            y_pred_fold = model_fold.predict(X_val_fold)
            smape_fold = calculate_smape(y_val_fold, y_pred_fold)
            
            cv_scores.append(smape_fold)
            logger.info(f"Fold {fold + 1} SMAPE: {smape_fold:.4f}")
        
        cv_results = {
            'mean_cv_smape': np.mean(cv_scores),
            'std_cv_smape': np.std(cv_scores),
            'cv_smape_scores': cv_scores
        }
        
        logger.info(f"CV Results - Mean SMAPE: {cv_results['mean_cv_smape']:.4f} (+/- {cv_results['std_cv_smape']:.4f})")
        
        return cv_results

# Legacy functions for backward compatibility
def smape(y_true, y_pred):
    """Legacy SMAPE function"""
    return calculate_smape(y_true, y_pred)

def mean_absolute_error(y_true, y_pred):
    """Legacy MAE function"""
    return sklearn_mae(y_true, y_pred)

def mean_squared_error(y_true, y_pred):
    """Legacy MSE function"""
    return sklearn_mse(y_true, y_pred)

def r2_score(y_true, y_pred):
    """Legacy R2 function"""
    return sklearn_r2(y_true, y_pred)