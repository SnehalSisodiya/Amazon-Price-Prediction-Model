"""
🎓 Smart Pricing Brain Trainer

This is where the magic happens! This script:
- 📚 Learns from your product data
- 🧠 Trains multiple smart pricing models
- 🎯 Picks the best model for your needs
- 📊 Shows you how well it's learning
- 💾 Saves everything safely for later

Just run this script and let it do the hard work for you!
"""
import os
import sys
import logging
import pandas as pd
import numpy as np
from datetime import datetime
import joblib
from pathlib import Path

# Setting up our workspace
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# Import our friendly helpers
from src.data.data_loader import DataLoader  # Helps load your data
from src.data.preprocessing import DataPreprocessor  # Cleans everything up
from src.features.feature_engineering import FeatureEngineer  # Finds important patterns
from src.models.regression_models import (
    RandomForestModel, XGBoostModel, LightGBMModel, LinearRegressionModel
)
from src.models.base_model import ModelEnsemble
from src.evaluation.metrics import calculate_all_metrics, compare_models, ModelValidator

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PricingModelTrainer:
    """Complete training pipeline for pricing models"""
    
    def __init__(self, config: dict = None):
        self.config = config or self.get_default_config()
        self.data_loader = DataLoader(self.config['data_dir'])
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer()
        self.validator = ModelValidator(cv_folds=self.config['cv_folds'])
        
        # Results storage
        self.results = {}
        self.models = {}
        self.best_model = None
        
        # Paths
        self.models_dir = Path(self.config['models_dir'])
        self.models_dir.mkdir(parents=True, exist_ok=True)
        
    def get_default_config(self) -> dict:
        """Get default configuration"""
        return {
            'data_dir': 'data',
            'models_dir': 'models/saved_models',
            'cv_folds': 5,
            'test_size': 0.2,
            'random_state': 42,
            'models_to_train': [
                'random_forest',
                'xgboost', 
                'lightgbm',
                'linear_regression'
            ],
            'ensemble_weights': None,  # Auto-determine based on performance
            'save_models': True,
            'create_submission': True
        }
    
    def load_and_prepare_data(self):
        """Load and prepare training data"""
        logger.info("Loading and preparing data...")
        
        try:
            # Load training data
            self.train_df = self.data_loader.load_train_data()
            logger.info(f"Loaded {len(self.train_df)} training samples")
            
            # Load test data
            self.test_df = self.data_loader.load_test_data()
            logger.info(f"Loaded {len(self.test_df)} test samples")
            
            # Get data statistics
            train_stats = self.data_loader.get_data_statistics(self.train_df)
            logger.info(f"Training data statistics: {train_stats}")
            
            # Prepare features and target
            logger.info("Preparing features...")
            self.X_train, self.train_features_df = self.preprocessor.prepare_features(
                self.train_df, fit=True
            )
            
            self.y_train = self.preprocessor.prepare_target(self.train_df)
            
            # Split into train/validation
            from sklearn.model_selection import train_test_split
            
            self.X_train_split, self.X_val_split, self.y_train_split, self.y_val_split = train_test_split(
                self.X_train, self.y_train, 
                test_size=self.config['test_size'], 
                random_state=self.config['random_state']
            )
            
            logger.info(f"Training features shape: {self.X_train.shape}")
            logger.info(f"Train split: {self.X_train_split.shape}, Val split: {self.X_val_split.shape}")
            
        except Exception as e:
            logger.error(f"Error in data preparation: {e}")
            raise
    
    def initialize_models(self):
        """Initialize all models to be trained"""
        logger.info("Initializing models...")
        
        self.models = {}
        
        if 'random_forest' in self.config['models_to_train']:
            self.models['random_forest'] = RandomForestModel(
                n_estimators=50,
                max_depth=None,
                min_samples_split=5,
                min_samples_leaf=2
            )
        
        if 'xgboost' in self.config['models_to_train']:
            self.models['xgboost'] = XGBoostModel(
                n_estimators=50,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8
            )
        
        if 'lightgbm' in self.config['models_to_train']:
            self.models['lightgbm'] = LightGBMModel(
                n_estimators=50,
                max_depth=-1,
                learning_rate=0.1,
                num_leaves=31
            )
        
        if 'linear_regression' in self.config['models_to_train']:
            self.models['linear_regression'] = LinearRegressionModel(
                regularization='ridge',
                alpha=1.0
            )
        
        logger.info(f"Initialized {len(self.models)} models: {list(self.models.keys())}")
    
    def train_models(self):
        """Train all models"""
        logger.info("Starting model training...")
        
        for model_name, model in self.models.items():
            try:
                logger.info(f"Training {model_name}...")
                
                # Train model
                model.train(
                    self.X_train_split, 
                    self.y_train_split,
                    self.X_val_split,
                    self.y_val_split
                )
                
                # Evaluate on validation set
                val_predictions = model.predict(self.X_val_split)
                val_metrics = calculate_all_metrics(self.y_val_split, val_predictions)
                
                # Cross-validation
                cv_results = self.validator.cross_validate_model(
                    model.model, self.X_train, self.y_train
                )
                
                # Store results
                self.results[model_name] = {
                    'val_metrics': val_metrics,
                    'cv_results': cv_results,
                    'model': model
                }
                
                logger.info(f"{model_name} - Val SMAPE: {val_metrics['smape']:.4f}, "
                           f"CV SMAPE: {cv_results['mean_cv_smape']:.4f}")
                
            except Exception as e:
                logger.error(f"Error training {model_name}: {e}")
                continue
    
    def create_ensemble(self):
        """Create ensemble of best performing models"""
        logger.info("Creating ensemble model...")
        
        if len(self.results) < 2:
            logger.warning("Not enough models for ensemble, using best single model")
            self.best_model = min(self.results.items(), key=lambda x: x[1]['val_metrics']['smape'])[1]['model']
            return
        
        # Determine ensemble weights based on performance
        if self.config['ensemble_weights'] is None:
            weights = []
            models_for_ensemble = []
            
            # Use inverse SMAPE as weights (lower SMAPE = higher weight)
            smapes = [(name, results['val_metrics']['smape']) for name, results in self.results.items()]
            smapes.sort(key=lambda x: x[1])  # Sort by SMAPE
            
            # Take top 3 models for ensemble
            top_models = smapes[:3]
            
            for model_name, smape in top_models:
                models_for_ensemble.append(self.results[model_name]['model'])
                # Weight = 1 / (1 + normalized_smape)
                weights.append(1.0 / (1.0 + smape / 100))
        
        else:
            models_for_ensemble = list(self.models.values())
            weights = self.config['ensemble_weights']
        
        # Create ensemble
        self.ensemble = ModelEnsemble(models_for_ensemble, weights)
        
        # Train ensemble (just sets the flag, individual models already trained)
        self.ensemble.train(self.X_train_split, self.y_train_split)
        
        # Evaluate ensemble
        ensemble_pred = self.ensemble.predict(self.X_val_split)
        ensemble_metrics = calculate_all_metrics(self.y_val_split, ensemble_pred)
        
        self.results['ensemble'] = {
            'val_metrics': ensemble_metrics,
            'model': self.ensemble
        }
        
        logger.info(f"Ensemble SMAPE: {ensemble_metrics['smape']:.4f}")
        
        # Set best model (ensemble or single model)
        best_name = min(self.results.items(), key=lambda x: x[1]['val_metrics']['smape'])[0]
        self.best_model = self.results[best_name]['model']
        
        logger.info(f"Best model: {best_name} (SMAPE: {self.results[best_name]['val_metrics']['smape']:.4f})")
    
    def save_models_and_preprocessors(self):
        """Save trained models and preprocessors"""
        if not self.config['save_models']:
            return
        
        logger.info("Saving models and preprocessors...")
        
        try:
            # Save individual models
            for model_name, results in self.results.items():
                if model_name != 'ensemble':  # Save ensemble separately
                    model_path = self.models_dir / f"{model_name}.joblib"
                    results['model'].save(str(model_path))
            
            # Save ensemble if created
            if 'ensemble' in self.results:
                ensemble_path = self.models_dir / "ensemble.joblib"
                self.ensemble.save(str(ensemble_path))
            
            # Save best model
            best_model_path = self.models_dir / "best_model.joblib"
            self.best_model.save(str(best_model_path))
            
            # Save preprocessor
            preprocessor_path = self.models_dir.parent / "preprocessor.joblib"
            self.preprocessor.save_preprocessor(str(preprocessor_path))
            
            # Save feature engineer
            feature_engineer_path = self.models_dir.parent / "feature_engineer.joblib"
            self.feature_engineer.save_feature_engineer(str(feature_engineer_path))
            
            # Save training results
            results_path = self.models_dir.parent / "training_results.joblib"
            training_results = {
                'results': {k: v for k, v in self.results.items() if k != 'ensemble'},
                'config': self.config,
                'feature_names': getattr(self.preprocessor, 'feature_columns', [])
            }
            joblib.dump(training_results, results_path)
            
            logger.info("All models and preprocessors saved successfully")
            
        except Exception as e:
            logger.error(f"Error saving models: {e}")
    
    def generate_test_predictions(self):
        """Generate predictions on test set"""
        if not self.config['create_submission']:
            return
        
        logger.info("Generating test set predictions...")
        
        try:
            # Prepare test features
            X_test, _ = self.preprocessor.prepare_features(self.test_df, fit=False)
            
            # Make predictions with best model
            log_predictions = self.best_model.predict(X_test)
            
            # Transform back to original scale
            predictions = self.preprocessor.inverse_transform_target(log_predictions)
            
            # Ensure positive predictions
            predictions = np.maximum(predictions, 0.01)
            
            # Create submission file
            submission_df = pd.DataFrame({
                'sample_id': self.test_df['sample_id'],
                'price': predictions
            })
            
            # Save submission
            submission_path = Path('test_out.csv')
            submission_df.to_csv(submission_path, index=False)
            
            logger.info(f"Test predictions saved to {submission_path}")
            logger.info(f"Prediction statistics: mean=${np.mean(predictions):.2f}, "
                       f"std=${np.std(predictions):.2f}, "
                       f"min=${np.min(predictions):.2f}, "
                       f"max=${np.max(predictions):.2f}")
            
        except Exception as e:
            logger.error(f"Error generating test predictions: {e}")
    
    def print_results_summary(self):
        """Print comprehensive results summary"""
        logger.info("=== TRAINING RESULTS SUMMARY ===")
        
        # Create comparison DataFrame
        comparison_data = []
        for model_name, results in self.results.items():
            if model_name != 'ensemble':
                metrics = results['val_metrics']
                cv_results = results.get('cv_results', {})
                
                comparison_data.append({
                    'Model': model_name,
                    'Val_SMAPE': f"{metrics['smape']:.4f}",
                    'Val_MAE': f"{metrics['mae']:.4f}",
                    'Val_RMSE': f"{metrics['rmse']:.4f}",
                    'CV_SMAPE': f"{cv_results.get('mean_cv_smape', 0):.4f}",
                    'CV_STD': f"{cv_results.get('std_cv_smape', 0):.4f}"
                })
        
        # Add ensemble if available
        if 'ensemble' in self.results:
            metrics = self.results['ensemble']['val_metrics']
            comparison_data.append({
                'Model': 'ensemble',
                'Val_SMAPE': f"{metrics['smape']:.4f}",
                'Val_MAE': f"{metrics['mae']:.4f}",
                'Val_RMSE': f"{metrics['rmse']:.4f}",
                'CV_SMAPE': 'N/A',
                'CV_STD': 'N/A'
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        print("\nModel Performance Comparison:")
        print(comparison_df.to_string(index=False))
        
        # Best model info
        if self.best_model:
            best_name = min(self.results.items(), key=lambda x: x[1]['val_metrics']['smape'])[0]
            best_smape = self.results[best_name]['val_metrics']['smape']
            print(f"\nBest Model: {best_name} (SMAPE: {best_smape:.4f})")
    
    def run_complete_pipeline(self):
        """Run the complete training pipeline"""
        logger.info("Starting complete training pipeline...")
        
        try:
            # Step 1: Load and prepare data
            self.load_and_prepare_data()
            
            # Step 2: Initialize models
            self.initialize_models()
            
            # Step 3: Train models
            self.train_models()
            
            # Step 4: Create ensemble
            self.create_ensemble()
            
            # Step 5: Save everything
            self.save_models_and_preprocessors()
            
            # Step 6: Generate test predictions
            self.generate_test_predictions()
            
            # Step 7: Print results
            self.print_results_summary()
            
            logger.info("Training pipeline completed successfully!")
            
        except Exception as e:
            logger.error(f"Pipeline failed with error: {e}")
            raise

def main():
    """Main function to run training"""
    # Configuration
    config = {
        'data_dir': 'data',
        'models_dir': 'models/saved_models',
        'cv_folds': 3,  # Reduced for faster training
        'test_size': 0.2,
        'random_state': 42,
        'models_to_train': ['random_forest', 'xgboost', 'lightgbm', 'linear_regression'],
        'save_models': True,
        'create_submission': True,
        'ensemble_weights': None,  # Auto-determine based on performance
        'n_jobs': -1  # Use all cores
    }
    
    # Create trainer and run pipeline
    trainer = PricingModelTrainer(config)
    trainer.run_complete_pipeline()

if __name__ == "__main__":
    main()