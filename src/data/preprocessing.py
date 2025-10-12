def handle_missing_values(data):
    # Fill missing numerical values with the mean
    for column in data.select_dtypes(include=['float64', 'int64']).columns:
        data[column].fillna(data[column].mean(), inplace=True)
    
    # Fill missing categorical values with the mode
    for column in data.select_dtypes(include=['object']).columns:
        data[column].fillna(data[column].mode()[0], inplace=True)
    
    return data

def encode_categorical_variables(data):
    # Convert categorical variables to dummy/indicator variables
    data = pd.get_dummies(data, drop_first=True)
    return data

"""
Data preprocessing module for Smart Product Pricing Challenge
"""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
import re
import logging
from typing import Tuple, Dict, Any, Optional
import pickle
import os

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataPreprocessor:
    """Comprehensive data preprocessing for the pricing challenge"""
    
    def __init__(self):
        self.text_vectorizer = None
        self.feature_scaler = None
        self.label_encoders = {}
        self.feature_columns = []
        
    def clean_text(self, text: str) -> str:
        """Clean and normalize text data"""
        if pd.isna(text) or not text:
            return ""
            
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove special characters but keep alphanumeric and spaces
        text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
        
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def extract_advanced_text_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Extract advanced features from catalog content"""
        features = df.copy()
        
        # Clean text
        features['clean_text'] = features['catalog_content'].apply(self.clean_text)
        
        # Basic text statistics
        features['text_length'] = features['clean_text'].str.len()
        features['word_count'] = features['clean_text'].str.split().str.len()
        features['unique_word_count'] = features['clean_text'].apply(
            lambda x: len(set(x.split())) if x else 0
        )
        
        # Extract numeric values (prices, quantities, sizes)
        features['numeric_values'] = features['clean_text'].apply(
            lambda x: len(re.findall(r'\d+', x)) if x else 0
        )
        
        # Brand detection (enhanced list)
        brand_keywords = [
            'apple', 'samsung', 'sony', 'dell', 'hp', 'lenovo', 'microsoft',
            'google', 'amazon', 'lg', 'asus', 'acer', 'canon', 'nikon',
            'panasonic', 'philips', 'xiaomi', 'huawei', 'oneplus', 'nintendo'
        ]
        
        for brand in brand_keywords:
            features[f'has_{brand}'] = features['clean_text'].str.contains(brand, na=False)
        
        # Premium keywords
        premium_keywords = [
            'pro', 'premium', 'ultra', 'max', 'plus', 'deluxe', 'professional',
            'advanced', 'elite', 'luxury', 'flagship', 'ultimate'
        ]
        
        features['premium_score'] = features['clean_text'].apply(
            lambda x: sum(1 for keyword in premium_keywords if keyword in str(x)) if x else 0
        )
        
        # Technology keywords
        tech_keywords = [
            'wireless', 'bluetooth', '5g', '4g', 'wifi', 'smart', 'ai',
            'machine learning', 'voice', 'touchscreen', 'oled', 'led'
        ]
        
        features['tech_score'] = features['clean_text'].apply(
            lambda x: sum(1 for keyword in tech_keywords if keyword in str(x)) if x else 0
        )
        
        # Extract IPQ (Item Pack Quantity)
        features['ipq_value'] = features['catalog_content'].apply(self._extract_ipq)
        
        # Category inference (simplified)
        categories = {
            'electronics': ['phone', 'laptop', 'computer', 'tablet', 'camera'],
            'clothing': ['shirt', 'pants', 'dress', 'shoes', 'jacket'],
            'home': ['furniture', 'kitchen', 'bedroom', 'living', 'decor'],
            'beauty': ['makeup', 'skincare', 'perfume', 'cosmetic', 'beauty']
        }
        
        for category, keywords in categories.items():
            features[f'category_{category}'] = features['clean_text'].apply(
                lambda x: any(keyword in str(x) for keyword in keywords) if x else False
            )
        
        return features
    
    def _extract_ipq(self, text: str) -> int:
        """Extract Item Pack Quantity from text"""
        if pd.isna(text):
            return 1
            
        # Look for IPQ pattern
        ipq_match = re.search(r'ipq[:\s]*(\d+)', str(text).lower())
        if ipq_match:
            return int(ipq_match.group(1))
        
        # Look for pack/quantity patterns
        pack_match = re.search(r'pack[:\s]*(\d+)', str(text).lower())
        if pack_match:
            return int(pack_match.group(1))
            
        quantity_match = re.search(r'quantity[:\s]*(\d+)', str(text).lower())
        if quantity_match:
            return int(quantity_match.group(1))
        
        return 1
    
    def create_text_features(self, df: pd.DataFrame, fit: bool = True) -> np.ndarray:
        """Create TF-IDF features from text"""
        texts = df['clean_text'].fillna('')
        
        if fit:
            self.text_vectorizer = TfidfVectorizer(
                max_features=1000,
                stop_words='english',
                ngram_range=(1, 2),
                min_df=2,
                max_df=0.95
            )
            text_features = self.text_vectorizer.fit_transform(texts)
        else:
            if self.text_vectorizer is None:
                raise ValueError("Text vectorizer not fitted. Call with fit=True first.")
            text_features = self.text_vectorizer.transform(texts)
        
        return text_features.toarray()
    
    def prepare_features(self, df: pd.DataFrame, fit: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Prepare all features for modeling"""
        # Extract text features
        df_features = self.extract_advanced_text_features(df)
        
        # Get numerical features
        numerical_cols = [
            'text_length', 'word_count', 'unique_word_count', 'numeric_values',
            'premium_score', 'tech_score', 'ipq_value'
        ]
        
        # Get boolean features (brand and category features)
        boolean_cols = [col for col in df_features.columns if col.startswith(('has_', 'category_'))]
        
        # Combine numerical and boolean features
        feature_cols = numerical_cols + boolean_cols
        numerical_features = df_features[feature_cols].fillna(0)
        
        # Convert boolean columns to integers
        for col in boolean_cols:
            numerical_features[col] = numerical_features[col].astype(int)
        
        # Scale features
        if fit:
            self.feature_scaler = StandardScaler()
            scaled_features = self.feature_scaler.fit_transform(numerical_features)
            self.feature_columns = feature_cols
        else:
            if self.feature_scaler is None:
                raise ValueError("Feature scaler not fitted. Call with fit=True first.")
            scaled_features = self.feature_scaler.transform(numerical_features[self.feature_columns])
        
        # Create text features
        text_features = self.create_text_features(df_features, fit=fit)
        
        # Combine all features
        all_features = np.hstack([scaled_features, text_features])
        
        return all_features, df_features
    
    def prepare_target(self, df: pd.DataFrame) -> np.ndarray:
        """Prepare target variable"""
        if 'price' not in df.columns:
            raise ValueError("Price column not found in dataframe")
        
        # Log transform prices to handle skewed distribution
        prices = df['price'].values
        log_prices = np.log1p(prices)  # log(1 + price) to handle zero prices
        
        return log_prices
    
    def inverse_transform_target(self, log_prices: np.ndarray) -> np.ndarray:
        """Convert log prices back to original scale"""
        return np.expm1(log_prices)  # exp(log_price) - 1
    
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                   test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """Split data into train/validation sets"""
        return train_test_split(X, y, test_size=test_size, random_state=random_state)
    
    def save_preprocessor(self, filepath: str):
        """Save the fitted preprocessor"""
        preprocessor_data = {
            'text_vectorizer': self.text_vectorizer,
            'feature_scaler': self.feature_scaler,
            'label_encoders': self.label_encoders,
            'feature_columns': self.feature_columns
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(preprocessor_data, f)
        
        logger.info(f"Preprocessor saved to {filepath}")
    
    def load_preprocessor(self, filepath: str):
        """Load a fitted preprocessor"""
        with open(filepath, 'rb') as f:
            preprocessor_data = pickle.load(f)
        
        self.text_vectorizer = preprocessor_data['text_vectorizer']
        self.feature_scaler = preprocessor_data['feature_scaler']
        self.label_encoders = preprocessor_data['label_encoders']
        self.feature_columns = preprocessor_data['feature_columns']
        
        logger.info(f"Preprocessor loaded from {filepath}")

# Legacy function for backward compatibility
def preprocess_data(data):
    """Legacy preprocessing function"""
    preprocessor = DataPreprocessor()
    features, _ = preprocessor.prepare_features(data, fit=True)
    return features