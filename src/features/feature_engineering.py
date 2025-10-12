"""
Feature engineering module for Smart Product Pricing Challenge
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import StandardScaler
import re
import logging
from typing import Tuple, Dict, List, Optional
import pickle
import os

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Advanced feature engineering for product pricing"""
    
    def __init__(self):
        self.tfidf_vectorizer = None
        self.pca_text = None
        self.pca_image = None
        self.feature_names = []
        
    def extract_text_features(self, df: pd.DataFrame, fit: bool = True) -> Dict[str, np.ndarray]:
        """Extract comprehensive text features"""
        text_features = {}
        
        # Clean and prepare text
        texts = df['catalog_content'].fillna('').astype(str)
        clean_texts = [self._clean_text(text) for text in texts]
        
        # 1. TF-IDF Features
        if fit:
            self.tfidf_vectorizer = TfidfVectorizer(
                max_features=500,
                stop_words='english',
                ngram_range=(1, 3),
                min_df=2,
                max_df=0.95
            )
            tfidf_features = self.tfidf_vectorizer.fit_transform(clean_texts)
        else:
            if self.tfidf_vectorizer is None:
                raise ValueError("TF-IDF vectorizer not fitted")
            tfidf_features = self.tfidf_vectorizer.transform(clean_texts)
        
        text_features['tfidf'] = tfidf_features.toarray()
        
        # 2. Manual text features
        manual_features = []
        for text in texts:
            features = self._extract_manual_text_features(text)
            manual_features.append(features)
        
        text_features['manual'] = np.array(manual_features)
        
        return text_features
    
    def _clean_text(self, text: str) -> str:
        """Clean text for processing"""
        if pd.isna(text) or not text:
            return ""
        
        text = str(text).lower()
        # Remove special characters but keep important ones
        text = re.sub(r'[^\w\s\-\.]', ' ', text)
        # Remove extra whitespaces
        text = re.sub(r'\s+', ' ', text).strip()
        return text
    
    def _extract_manual_text_features(self, text: str) -> List[float]:
        """Extract manual text features"""
        if pd.isna(text) or not text:
            return [0] * 20  # Return zeros for all features
        
        text_str = str(text).lower()
        words = text_str.split()
        
        features = []
        
        # Basic text statistics
        features.append(len(text_str))  # Character count
        features.append(len(words))     # Word count
        features.append(len(set(words)))  # Unique words
        features.append(np.mean([len(word) for word in words]) if words else 0)  # Avg word length
        
        # Numeric features
        numbers = re.findall(r'\d+', text_str)
        features.append(len(numbers))  # Number count
        features.append(np.mean([int(num) for num in numbers]) if numbers else 0)  # Avg number
        
        # Brand presence (simplified)
        brands = ['apple', 'samsung', 'sony', 'dell', 'hp', 'microsoft', 'google', 'amazon']
        features.append(sum(1 for brand in brands if brand in text_str))
        
        # Premium indicators
        premium_words = ['pro', 'premium', 'ultra', 'max', 'plus', 'deluxe', 'professional']
        features.append(sum(1 for word in premium_words if word in text_str))
        
        # Technology keywords
        tech_words = ['wireless', 'bluetooth', '5g', '4g', 'wifi', 'smart', 'ai', 'hd', '4k']
        features.append(sum(1 for word in tech_words if word in text_str))
        
        # Size/capacity indicators
        size_pattern = r'\d+\s*(gb|mb|tb|inch|"|cm|mm)'
        features.append(len(re.findall(size_pattern, text_str)))
        
        # Color mentions
        colors = ['black', 'white', 'red', 'blue', 'green', 'silver', 'gold', 'gray', 'pink']
        features.append(sum(1 for color in colors if color in text_str))
        
        # Pack quantity (IPQ)
        ipq_match = re.search(r'ipq[:\s]*(\d+)', text_str)
        features.append(int(ipq_match.group(1)) if ipq_match else 1)
        
        # Price-related words
        price_words = ['cheap', 'affordable', 'expensive', 'budget', 'cost', 'value']
        features.append(sum(1 for word in price_words if word in text_str))
        
        # Category hints
        electronics = ['phone', 'laptop', 'computer', 'tablet', 'camera', 'headphone']
        features.append(sum(1 for word in electronics if word in text_str))
        
        clothing = ['shirt', 'pants', 'dress', 'shoes', 'jacket', 'clothing']
        features.append(sum(1 for word in clothing if word in text_str))
        
        home = ['furniture', 'kitchen', 'bedroom', 'home', 'chair', 'table']
        features.append(sum(1 for word in home if word in text_str))
        
        # Sentiment indicators (simplified)
        positive_words = ['excellent', 'great', 'best', 'amazing', 'perfect', 'love']
        features.append(sum(1 for word in positive_words if word in text_str))
        
        negative_words = ['bad', 'poor', 'worst', 'terrible', 'hate', 'awful']
        features.append(sum(1 for word in negative_words if word in text_str))
        
        # Special characters and formatting
        features.append(text_str.count('!'))
        features.append(text_str.count('?'))
        
        return features
    
    def create_combined_features(self, text_features: Dict[str, np.ndarray], 
                               reduce_dimensions: bool = True) -> np.ndarray:
        """Combine all features into a single feature matrix"""
        feature_matrices = []
        
        # Add text features
        for feature_type, features in text_features.items():
            if reduce_dimensions and features.shape[1] > 100:
                # Apply dimensionality reduction for large feature sets
                if feature_type == 'tfidf':
                    if self.pca_text is None:
                        self.pca_text = TruncatedSVD(n_components=50)
                        reduced_features = self.pca_text.fit_transform(features)
                    else:
                        reduced_features = self.pca_text.transform(features)
                    feature_matrices.append(reduced_features)
                else:
                    feature_matrices.append(features)
            else:
                feature_matrices.append(features)
        
        # Combine all features
        if len(feature_matrices) > 1:
            combined_features = np.hstack(feature_matrices)
        else:
            combined_features = feature_matrices[0]
        
        logger.info(f"Combined features shape: {combined_features.shape}")
        return combined_features
    
    def save_feature_engineer(self, filepath: str):
        """Save the feature engineer state"""
        state = {
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'pca_text': self.pca_text,
            'feature_names': self.feature_names
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        
        logger.info(f"Feature engineer saved to {filepath}")
    
    def load_feature_engineer(self, filepath: str):
        """Load the feature engineer state"""
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        
        self.tfidf_vectorizer = state['tfidf_vectorizer']
        self.pca_text = state['pca_text']
        self.feature_names = state['feature_names']
        
        logger.info(f"Feature engineer loaded from {filepath}")

# Legacy functions for backward compatibility  
def create_text_features(data):
    """Legacy function to create text features"""
    if 'catalog_content' in data.columns:
        data['text_length'] = data['catalog_content'].apply(len)
        data['text_word_count'] = data['catalog_content'].apply(lambda x: len(str(x).split()))
    elif 'description' in data.columns:
        data['text_length'] = data['description'].apply(len)
        data['text_word_count'] = data['description'].apply(lambda x: len(x.split()))
    return data

def create_image_features(data):
    """Legacy function to create image features"""
    # Placeholder for actual image feature extraction logic
    data['image_feature_1'] = 0  # Replace with actual feature extraction
    data['image_feature_2'] = 0  # Replace with actual feature extraction
    return data

def feature_engineering(data):
    """Legacy main function to perform feature engineering"""
    data = create_text_features(data)
    data = create_image_features(data)
    return data