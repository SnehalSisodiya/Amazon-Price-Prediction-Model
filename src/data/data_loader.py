"""
🎯 Smart Product Data Manager

This friendly helper manages all your product data:
- 📥 Loads your product catalogs
- 🧹 Keeps everything organized
- 📊 Prepares data for analysis
- 🖼️ Handles product images
- 📝 Processes product descriptions

Think of it as your personal data assistant! 
"""
import pandas as pd
import numpy as np
from pathlib import Path
import os
import logging
from typing import Tuple, Optional, Dict, Any
import sys
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))
from src.utils.helpers import download_images, load_image, extract_text_features

# Setup a friendly logger to keep you informed
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataLoader:
    """Your friendly data handling assistant! 🤗
    
    This helper makes sure all your product data is:
    - 📁 Properly organized
    - ✨ Clean and ready to use
    - 🔄 Up to date
    """
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        self.external_dir = self.data_dir / "external"
        
        # Create directories if they don't exist
        for dir_path in [self.raw_dir, self.processed_dir, self.external_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
    
    def load_train_data(self, file_name: str = "train.csv") -> pd.DataFrame:
        """Load training data"""
        file_path = self.raw_dir / file_name
        if not file_path.exists():
            # Try sample data if main file doesn't exist
            file_path = self.raw_dir / "sample_train.csv"
            
        if not file_path.exists():
            raise FileNotFoundError(f"Training data not found at {file_path}")
            
        df = pd.read_csv(file_path)
        logger.info(f"Loaded training data: {df.shape}")
        return df
    
    def load_test_data(self, file_name: str = "test.csv") -> pd.DataFrame:
        """Load test data"""
        file_path = self.raw_dir / file_name
        if not file_path.exists():
            # Try sample data if main file doesn't exist
            file_path = self.raw_dir / "sample_test.csv"
            
        if not file_path.exists():
            raise FileNotFoundError(f"Test data not found at {file_path}")
            
        df = pd.read_csv(file_path)
        logger.info(f"Loaded test data: {df.shape}")
        return df
    
    def download_and_cache_images(self, df: pd.DataFrame, force_redownload: bool = False) -> Dict[int, str]:
        """Download images and return mapping of sample_id to image_path"""
        image_dir = self.external_dir / "images"
        image_dir.mkdir(exist_ok=True)
        
        image_mapping = {}
        
        for idx, row in df.iterrows():
            sample_id = row['sample_id']
            image_path = image_dir / f"{sample_id}.jpg"
            
            if image_path.exists() and not force_redownload:
                image_mapping[sample_id] = str(image_path)
                continue
                
            if pd.notna(row.get('image_link')):
                try:
                    # Use the download_images function from helpers
                    sample_df = pd.DataFrame([row])
                    paths = download_images(sample_df, str(image_dir), max_retries=2)
                    
                    if paths and paths[0]:
                        image_mapping[sample_id] = paths[0]
                    else:
                        logger.warning(f"Failed to download image for sample {sample_id}")
                        
                except Exception as e:
                    logger.error(f"Error downloading image for sample {sample_id}: {e}")
        
        logger.info(f"Downloaded/cached {len(image_mapping)} images")
        return image_mapping
    
    def extract_text_features_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract text features for all samples"""
        features_list = []
        
        for idx, row in df.iterrows():
            text = row.get('catalog_content', '')
            features = extract_text_features(text)
            features['sample_id'] = row['sample_id']
            features_list.append(features)
        
        features_df = pd.DataFrame(features_list)
        logger.info(f"Extracted text features for {len(features_df)} samples")
        return features_df
    
    def load_processed_features(self, file_name: str) -> Optional[pd.DataFrame]:
        """Load processed features from cache"""
        file_path = self.processed_dir / file_name
        if file_path.exists():
            return pd.read_csv(file_path)
        return None
    
    def save_processed_features(self, df: pd.DataFrame, file_name: str):
        """Save processed features to cache"""
        file_path = self.processed_dir / file_name
        df.to_csv(file_path, index=False)
        logger.info(f"Saved processed features to {file_path}")
    
    def get_data_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get basic statistics about the dataset"""
        stats = {
            'total_samples': len(df),
            'missing_values': df.isnull().sum().to_dict(),
            'data_types': df.dtypes.to_dict(),
        }
        
        if 'price' in df.columns:
            stats['price_stats'] = {
                'mean': df['price'].mean(),
                'median': df['price'].median(),
                'std': df['price'].std(),
                'min': df['price'].min(),
                'max': df['price'].max()
            }
        
        return stats

# Legacy functions for backward compatibility
def load_data(file_path):
    import pandas as pd
    
    try:
        data = pd.read_csv(file_path)
        return data
    except Exception as e:
        print(f"Error loading data from {file_path}: {e}")
        return None

def load_train_data(train_file_path):
    return load_data(train_file_path)

def load_test_data(test_file_path):
    return load_data(test_file_path)