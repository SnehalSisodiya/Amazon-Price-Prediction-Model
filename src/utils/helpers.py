"""
Utility functions for the Smart Product Pricing Challenge
"""
import requests
import os
import time
import pandas as pd
from PIL import Image
import numpy as np
from typing import Optional, List
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_images(df: pd.DataFrame, 
                   image_dir: str = "data/external/images",
                   max_retries: int = 3,
                   delay: float = 1.0) -> List[str]:
    """
    Download images from URLs in the dataframe
    
    Args:
        df: DataFrame with 'sample_id' and 'image_link' columns
        image_dir: Directory to save images
        max_retries: Maximum number of retry attempts
        delay: Delay between requests in seconds
        
    Returns:
        List of downloaded image file paths
    """
    os.makedirs(image_dir, exist_ok=True)
    downloaded_paths = []
    
    for idx, row in df.iterrows():
        sample_id = row['sample_id']
        image_url = row['image_link']
        
        if pd.isna(image_url) or not image_url:
            logger.warning(f"No image URL for sample {sample_id}")
            downloaded_paths.append(None)
            continue
            
        image_path = os.path.join(image_dir, f"{sample_id}.jpg")
        
        # Skip if already downloaded
        if os.path.exists(image_path):
            downloaded_paths.append(image_path)
            continue
            
        # Download with retries
        success = False
        for attempt in range(max_retries):
            try:
                response = requests.get(image_url, timeout=30)
                response.raise_for_status()
                
                # Save image
                with open(image_path, 'wb') as f:
                    f.write(response.content)
                    
                # Verify image can be opened
                with Image.open(image_path) as img:
                    img.verify()
                    
                downloaded_paths.append(image_path)
                success = True
                logger.info(f"Downloaded image for sample {sample_id}")
                break
                
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed for sample {sample_id}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(delay * (attempt + 1))  # Exponential backoff
                    
        if not success:
            logger.error(f"Failed to download image for sample {sample_id}")
            downloaded_paths.append(None)
            
        # Add delay between requests to avoid throttling
        time.sleep(delay)
    
    return downloaded_paths

def load_image(image_path: str, target_size: tuple = (224, 224)) -> Optional[np.ndarray]:
    """
    Load and preprocess an image
    
    Args:
        image_path: Path to the image file
        target_size: Target size for resizing
        
    Returns:
        Preprocessed image array or None if failed
    """
    try:
        with Image.open(image_path) as img:
            # Convert to RGB if necessary
            if img.mode != 'RGB':
                img = img.convert('RGB')
                
            # Resize image
            img = img.resize(target_size, Image.Resampling.LANCZOS)
            
            # Convert to array and normalize
            img_array = np.array(img) / 255.0
            
            return img_array
            
    except Exception as e:
        logger.error(f"Failed to load image {image_path}: {e}")
        return None

def extract_text_features(text: str) -> dict:
    """
    Extract basic features from catalog text
    
    Args:
        text: Catalog content text
        
    Returns:
        Dictionary of text features
    """
    if pd.isna(text) or not text:
        return {
            'text_length': 0,
            'word_count': 0,
            'has_price_keywords': False,
            'has_brand_keywords': False,
            'ipq_value': 1
        }
    
    text_lower = text.lower()
    words = text_lower.split()
    
    # Extract IPQ (Item Pack Quantity)
    ipq_value = 1
    for i, word in enumerate(words):
        if 'ipq' in word and i + 1 < len(words):
            try:
                ipq_value = int(words[i + 1].replace(':', '').replace(',', ''))
                break
            except ValueError:
                pass
    
    # Check for price-related keywords
    price_keywords = ['premium', 'pro', 'ultra', 'max', 'plus', 'deluxe', 'professional']
    has_price_keywords = any(keyword in text_lower for keyword in price_keywords)
    
    # Check for brand keywords
    brand_keywords = ['apple', 'samsung', 'sony', 'dell', 'hp', 'lenovo', 'microsoft', 'google']
    has_brand_keywords = any(keyword in text_lower for keyword in brand_keywords)
    
    return {
        'text_length': len(text),
        'word_count': len(words),
        'has_price_keywords': has_price_keywords,
        'has_brand_keywords': has_brand_keywords,
        'ipq_value': ipq_value
    }

def calculate_smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Symmetric Mean Absolute Percentage Error
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        SMAPE score
    """
    numerator = np.abs(y_true - y_pred)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    
    # Avoid division by zero
    mask = denominator != 0
    smape = np.mean(numerator[mask] / denominator[mask]) * 100
    
    return smape

def create_submission_file(sample_ids: List, predictions: List[float], output_path: str):
    """
    Create submission file in required format
    
    Args:
        sample_ids: List of sample IDs
        predictions: List of predicted prices
        output_path: Output file path
    """
    submission_df = pd.DataFrame({
        'sample_id': sample_ids,
        'price': predictions
    })
    
    submission_df.to_csv(output_path, index=False)
    logger.info(f"Submission file saved to {output_path}")

# Legacy functions for backward compatibility
def load_data(file_path):
    import pandas as pd
    return pd.read_csv(file_path)

def save_data(data, file_path):
    data.to_csv(file_path, index=False)

def preprocess_data(data):
    # Example preprocessing steps
    data.fillna(method='ffill', inplace=True)
    return data

def encode_categorical(data, columns):
    for column in columns:
        data[column] = data[column].astype('category').cat.codes
    return data

def split_data(data, target_column):
    X = data.drop(columns=[target_column])
    y = data[target_column]
    return X, y

def evaluate_model(model, X_test, y_test):
    from sklearn.metrics import mean_squared_error
    predictions = model.predict(X_test)
    return mean_squared_error(y_test, predictions)