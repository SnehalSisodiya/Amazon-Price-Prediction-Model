"""
Generate final predictions for Smart Product Pricing Challenge
"""
import os
import sys
import logging
import pandas as pd
import numpy as np
from pathlib import Path
import joblib

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from src.data.data_loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.features.feature_engineering import FeatureEngineer
from src.utils.helpers import create_submission_file

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PredictionGenerator:
    """Generate final predictions for test set"""
    
    def __init__(self):
        self.data_loader = DataLoader()
        self.preprocessor = DataPreprocessor()
        self.feature_engineer = FeatureEngineer()
        self.model = None
        
    def load_trained_model(self, model_path: str = "models/saved_models/best_model.joblib"):
        """Load the best trained model"""
        try:
            if os.path.exists(model_path):
                self.model = joblib.load(model_path)
                logger.info(f"Loaded model from {model_path}")
            else:
                logger.warning(f"Model file not found: {model_path}")
                return False
            return True
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def load_preprocessors(self):
        """Load trained preprocessors"""
        try:
            # Load preprocessor
            preprocessor_path = "models/preprocessor.joblib"
            if os.path.exists(preprocessor_path):
                self.preprocessor.load_preprocessor(preprocessor_path)
                logger.info("Loaded fitted preprocessor")
            
            # Load feature engineer
            feature_engineer_path = "models/feature_engineer.joblib"
            if os.path.exists(feature_engineer_path):
                self.feature_engineer.load_feature_engineer(feature_engineer_path)
                logger.info("Loaded fitted feature engineer")
                
        except Exception as e:
            logger.warning(f"Could not load preprocessors: {e}")
    
    def generate_predictions(self, test_file: str = "data/raw/test.csv", 
                           output_file: str = "test_out.csv") -> bool:
        """Generate predictions for test file"""
        try:
            # Try to load the actual test file first, then sample file
            if os.path.exists(test_file):
                test_df = pd.read_csv(test_file)
                logger.info(f"Loaded test data from {test_file}: {len(test_df)} samples")
            else:
                # Fallback to sample test file
                sample_test_file = "data/raw/sample_test.csv"
                if os.path.exists(sample_test_file):
                    test_df = pd.read_csv(sample_test_file)
                    logger.info(f"Loaded sample test data from {sample_test_file}: {len(test_df)} samples")
                else:
                    logger.error("No test file found")
                    return False
            
            # Validate required columns
            required_cols = ['sample_id', 'catalog_content']
            missing_cols = [col for col in required_cols if col not in test_df.columns]
            if missing_cols:
                logger.error(f"Missing required columns: {missing_cols}")
                return False
            
            # Generate predictions
            if self.model and hasattr(self.preprocessor, 'prepare_features'):
                # Use trained model and preprocessor
                logger.info("Using trained model for predictions")
                X_test, _ = self.preprocessor.prepare_features(test_df, fit=False)
                log_predictions = self.model.predict(X_test)
                predictions = self.preprocessor.inverse_transform_target(log_predictions)
            else:
                # Fallback to heuristic predictions
                logger.info("Using heuristic predictions (fallback)")
                predictions = self._heuristic_predictions(test_df)
            
            # Ensure positive predictions
            predictions = np.maximum(predictions, 0.01)
            
            # Create submission DataFrame
            submission_df = pd.DataFrame({
                'sample_id': test_df['sample_id'],
                'price': predictions
            })
            
            # Validate submission format
            if not self._validate_submission(submission_df, test_df):
                logger.error("Submission validation failed")
                return False
            
            # Save submission file
            submission_df.to_csv(output_file, index=False)
            
            # Log statistics
            self._log_prediction_statistics(predictions, output_file)
            
            logger.info(f"Predictions successfully saved to {output_file}")
            return True
            
        except Exception as e:
            logger.error(f"Error generating predictions: {e}")
            return False
    
    def _heuristic_predictions(self, df: pd.DataFrame) -> np.ndarray:
        """Generate heuristic-based predictions as fallback"""
        predictions = []
        
        for _, row in df.iterrows():
            text = str(row['catalog_content']).lower()
            
            # Base price
            price = 50.0
            
            # Brand multipliers
            if any(brand in text for brand in ['apple', 'iphone']):
                price *= 12
            elif any(brand in text for brand in ['samsung', 'galaxy']):
                price *= 8
            elif any(brand in text for brand in ['sony', 'dell', 'hp']):
                price *= 6
            elif any(brand in text for brand in ['microsoft', 'google']):
                price *= 7
            
            # Premium keywords
            if any(word in text for word in ['pro', 'ultra', 'max', 'premium']):
                price *= 1.6
            elif any(word in text for word in ['plus', 'advanced', 'elite']):
                price *= 1.3
            
            # Technology keywords  
            if any(word in text for word in ['5g', 'wireless', 'bluetooth']):
                price *= 1.2
            elif any(word in text for word in ['4g', 'wifi', 'smart']):
                price *= 1.1
            
            # Storage/memory indicators
            if any(word in text for word in ['1tb', '512gb']):
                price *= 1.5
            elif any(word in text for word in ['256gb', '128gb']):
                price *= 1.3
            elif any(word in text for word in ['64gb', '32gb']):
                price *= 1.1
            
            # RAM indicators
            if any(word in text for word in ['32gb', '16gb']):
                price *= 1.4
            elif any(word in text for word in ['8gb', '12gb']):
                price *= 1.2
            
            # Category adjustments
            if any(word in text for word in ['laptop', 'computer', 'macbook']):
                price *= 10
            elif any(word in text for word in ['phone', 'smartphone', 'mobile']):
                price *= 8  
            elif any(word in text for word in ['tablet', 'ipad']):
                price *= 6
            elif any(word in text for word in ['headphone', 'earphone', 'airpods']):
                price *= 3
            elif any(word in text for word in ['watch', 'smartwatch']):
                price *= 4
            elif any(word in text for word in ['camera', 'lens']):
                price *= 5
            elif any(word in text for word in ['console', 'gaming', 'playstation', 'xbox']):
                price *= 7
            
            # Screen size adjustments
            if any(word in text for word in ['15"', '17"', '27"', 'inch']):
                price *= 1.3
            elif any(word in text for word in ['13"', '14"', '21"']):
                price *= 1.2
            
            # Color premiums (some colors indicate premium models)
            if any(word in text for word in ['gold', 'rose gold', 'platinum']):
                price *= 1.1
            
            # Pack quantity adjustments
            if 'ipq' in text:
                # Try to extract IPQ value
                import re
                ipq_match = re.search(r'ipq[:\s]*(\d+)', text)
                if ipq_match:
                    ipq_value = int(ipq_match.group(1))
                    if ipq_value > 1:
                        price *= ipq_value * 0.85  # Bulk discount
            
            # Add some realistic variance
            import random
            random.seed(hash(text) % (2**32))  # Deterministic randomness based on text
            variance = random.uniform(0.85, 1.15)
            price *= variance
            
            # Apply price floor and ceiling
            price = max(price, 1.0)  # Minimum $1
            price = min(price, 10000.0)  # Maximum $10,000
            
            predictions.append(price)
        
        return np.array(predictions)
    
    def _validate_submission(self, submission_df: pd.DataFrame, test_df: pd.DataFrame) -> bool:
        """Validate submission format"""
        try:
            # Check required columns
            if not all(col in submission_df.columns for col in ['sample_id', 'price']):
                logger.error("Submission missing required columns")
                return False
            
            # Check row count
            if len(submission_df) != len(test_df):
                logger.error(f"Row count mismatch: submission has {len(submission_df)}, test has {len(test_df)}")
                return False
            
            # Check for missing sample_ids
            missing_ids = set(test_df['sample_id']) - set(submission_df['sample_id'])
            if missing_ids:
                logger.error(f"Missing sample_ids: {list(missing_ids)[:10]}...")
                return False
            
            # Check for valid prices
            if submission_df['price'].isna().any():
                logger.error("Submission contains NaN prices")
                return False
            
            if (submission_df['price'] <= 0).any():
                logger.error("Submission contains non-positive prices")
                return False
            
            logger.info("Submission validation passed")
            return True
            
        except Exception as e:
            logger.error(f"Validation error: {e}")
            return False
    
    def _log_prediction_statistics(self, predictions: np.ndarray, output_file: str):
        """Log prediction statistics"""
        stats = {
            'count': len(predictions),
            'mean': np.mean(predictions),
            'median': np.median(predictions),
            'std': np.std(predictions), 
            'min': np.min(predictions),
            'max': np.max(predictions),
            'q25': np.percentile(predictions, 25),
            'q75': np.percentile(predictions, 75)
        }
        
        logger.info("Prediction Statistics:")
        logger.info(f"  Count: {stats['count']}")
        logger.info(f"  Mean: ${stats['mean']:.2f}")
        logger.info(f"  Median: ${stats['median']:.2f}")
        logger.info(f"  Std: ${stats['std']:.2f}")
        logger.info(f"  Min: ${stats['min']:.2f}")
        logger.info(f"  Max: ${stats['max']:.2f}")
        logger.info(f"  Q25: ${stats['q25']:.2f}")
        logger.info(f"  Q75: ${stats['q75']:.2f}")
        
        # Price distribution
        price_ranges = [
            (0, 50, "Under $50"),
            (50, 100, "$50-$100"),
            (100, 500, "$100-$500"), 
            (500, 1000, "$500-$1000"),
            (1000, float('inf'), "Over $1000")
        ]
        
        logger.info("Price Distribution:")
        for low, high, label in price_ranges:
            if high == float('inf'):
                count = np.sum(predictions >= low)
            else:
                count = np.sum((predictions >= low) & (predictions < high))
            percentage = (count / len(predictions)) * 100
            logger.info(f"  {label}: {count} ({percentage:.1f}%)")

def main():
    """Main function"""
    logger.info("Starting prediction generation...")
    
    # Create prediction generator
    generator = PredictionGenerator()
    
    # Try to load trained model and preprocessors
    model_loaded = generator.load_trained_model()
    if model_loaded:
        generator.load_preprocessors()
    else:
        logger.warning("No trained model found, will use heuristic predictions")
    
    # Generate predictions
    success = generator.generate_predictions()
    
    if success:
        logger.info("Prediction generation completed successfully!")
        
        # Verify output file
        if os.path.exists("test_out.csv"):
            df = pd.read_csv("test_out.csv")
            logger.info(f"Output file verification: {len(df)} rows, columns: {list(df.columns)}")
            print("\nFirst few predictions:")
            print(df.head(10))
        
    else:
        logger.error("Prediction generation failed!")
        sys.exit(1)

if __name__ == "__main__":
    main()