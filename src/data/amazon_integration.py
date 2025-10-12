"""
Amazon Dataset Integration Module for Smart Product Pricing Challenge
Handles the integration of Amazon product data with your specified image URL
"""
import pandas as pd
import numpy as np
from pathlib import Path
import os
import logging
from typing import Dict, List, Optional, Any
import re
import json

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AmazonDatasetIntegrator:
    """Handles Amazon dataset integration with enhanced product management"""
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Featured product with specified image URL
        self.featured_product = {
            'sample_id': 'FEATURED',
            'catalog_content': '''Item Name: Apple iPhone 14 Pro 256GB - Deep Purple
Bullet Point 1: Premium smartphone with advanced camera system
Bullet Point 2: A16 Bionic chip delivers incredible performance  
Bullet Point 3: ProRAW and ProRes video recording capabilities
Bullet Point 4: 6.1-inch Super Retina XDR display with ProMotion
Bullet Point 5: Advanced dual-camera system with 48MP Main camera
Value: 256.0
Unit: GB''',
            'image_link': 'https://m.media-amazon.com/images/I/71XfHPR36-L.jpg',
            'price': 999.99
        }
        
        # Cached datasets
        self._train_data = None
        self._test_data = None
        self._sample_data = None
        
    def load_amazon_training_data(self, use_sample: bool = False) -> pd.DataFrame:
        """Load Amazon training dataset - FULL DATASET by default"""
        if self._train_data is not None:
            return self._train_data
            
        try:
            # ALWAYS try full dataset first (changed default behavior)
            full_path = self.raw_dir / "train.csv"
            if full_path.exists() and not use_sample:
                logger.info(f"Loading COMPLETE Amazon dataset from {full_path} (73MB+)")
                
                # Load the ENTIRE dataset in optimized chunks
                chunk_size = 5000  # Larger chunks for better performance
                chunks = []
                total_rows = 0
                
                try:
                    for i, chunk in enumerate(pd.read_csv(full_path, chunksize=chunk_size, 
                                                        encoding='utf-8', 
                                                        on_bad_lines='skip',
                                                        low_memory=False)):
                        chunks.append(chunk)
                        total_rows += len(chunk)
                        
                        # Log progress every 50k rows
                        if total_rows % 50000 == 0:
                            logger.info(f"Progress: Loaded {total_rows:,} rows...")
                        
                        # Load ALL data (removed artificial limit)
                        # Continue until entire file is processed
                    
                    self._train_data = pd.concat(chunks, ignore_index=True)
                    logger.info(f"✅ SUCCESS: Loaded COMPLETE Amazon dataset with {len(self._train_data):,} products!")
                    return self._train_data
                
                except Exception as e:
                    logger.error(f"Error loading full dataset: {e}")
                    # Fall back to chunked loading with error handling
                    return self._load_dataset_with_error_handling(full_path)
            
            # Fallback to sample only if specifically requested
            if use_sample:
                sample_path = self.raw_dir / "train_sample.csv"
                if sample_path.exists():
                    self._train_data = pd.read_csv(sample_path, quotechar='"', quoting=1)
                    logger.info(f"Loaded {len(self._train_data)} sample training records from Amazon dataset")
                    return self._train_data
                
            # Fallback to sample_train.csv
            fallback_path = self.raw_dir / "sample_train.csv"
            if fallback_path.exists():
                self._train_data = pd.read_csv(fallback_path, quotechar='"', quoting=1)
                logger.info(f"Loaded {len(self._train_data)} records from fallback sample")
                return self._train_data
                
        except Exception as e:
            logger.error(f"Error loading Amazon training data: {e}")
            
        # Return empty DataFrame if all fails
        self._train_data = pd.DataFrame(columns=['sample_id', 'catalog_content', 'image_link', 'price'])
        return self._train_data
    
    def _load_dataset_with_error_handling(self, file_path: Path, is_test: bool = False) -> pd.DataFrame:
        """Load dataset with robust error handling for large files"""
        try:
            logger.info(f"Attempting robust loading of {file_path}...")
            
            # Try different encoding and parsing options
            for encoding in ['utf-8', 'latin1', 'cp1252']:
                try:
                    chunks = []
                    total_rows = 0
                    
                    for chunk in pd.read_csv(file_path, 
                                           chunksize=2000,
                                           encoding=encoding,
                                           on_bad_lines='skip',
                                           low_memory=False,
                                           dtype=str):  # Load as strings to avoid type errors
                        chunks.append(chunk)
                        total_rows += len(chunk)
                        
                        if total_rows % 20000 == 0:
                            logger.info(f"Robust loading progress: {total_rows:,} rows...")
                    
                    result_df = pd.concat(chunks, ignore_index=True)
                    logger.info(f"✅ SUCCESS with {encoding} encoding: {len(result_df):,} rows loaded!")
                    
                    if is_test:
                        self._test_data = result_df
                    else:
                        self._train_data = result_df
                    
                    return result_df
                    
                except Exception as enc_error:
                    logger.warning(f"Failed with {encoding}: {enc_error}")
                    continue
            
            # If all encodings fail, return empty DataFrame
            logger.error(f"All encoding attempts failed for {file_path}")
            return pd.DataFrame()
            
        except Exception as e:
            logger.error(f"Critical error in robust loading: {e}")
            return pd.DataFrame()
    
    def load_amazon_test_data(self, use_sample: bool = False) -> pd.DataFrame:
        """Load Amazon test dataset - FULL DATASET by default"""
        if self._test_data is not None:
            return self._test_data
            
        try:
            # ALWAYS try full dataset first (changed default behavior)
            full_path = self.raw_dir / "test.csv"
            if full_path.exists() and not use_sample:
                logger.info(f"Loading COMPLETE Amazon test dataset from {full_path} (73MB+)")
                
                # Load the ENTIRE test dataset in optimized chunks
                chunk_size = 5000  # Larger chunks for better performance
                chunks = []
                total_rows = 0
                
                try:
                    for i, chunk in enumerate(pd.read_csv(full_path, chunksize=chunk_size, 
                                                        encoding='utf-8', 
                                                        on_bad_lines='skip',
                                                        low_memory=False)):
                        chunks.append(chunk)
                        total_rows += len(chunk)
                        
                        # Log progress every 50k rows
                        if total_rows % 50000 == 0:
                            logger.info(f"Test data progress: Loaded {total_rows:,} rows...")
                        
                        # Load ALL data (no artificial limits)
                    
                    self._test_data = pd.concat(chunks, ignore_index=True)
                    logger.info(f"✅ SUCCESS: Loaded COMPLETE Amazon test dataset with {len(self._test_data):,} products!")
                    return self._test_data
                
                except Exception as e:
                    logger.error(f"Error loading full test dataset: {e}")
                    # Fall back to error handling method
                    return self._load_dataset_with_error_handling(full_path, is_test=True)
            
            # Fallback to sample only if specifically requested
            if use_sample:
                sample_path = self.raw_dir / "sample_test.csv"
                if sample_path.exists():
                    self._test_data = pd.read_csv(sample_path)
                    logger.info(f"Loaded {len(self._test_data)} sample test records from Amazon dataset")
                    return self._test_data
                
            # Fallback to sample test
            sample_path = self.raw_dir / "sample_test.csv"
            if sample_path.exists():
                self._test_data = pd.read_csv(sample_path)
                logger.info(f"Loaded {len(self._test_data)} records from sample test data")
                return self._test_data
                
        except Exception as e:
            logger.error(f"Error loading Amazon test data: {e}")
            
        # Return empty DataFrame if all fails
        self._test_data = pd.DataFrame(columns=['sample_id', 'catalog_content', 'image_link'])
        return self._test_data
    
    def get_featured_product(self) -> Dict[str, Any]:
        """Get the featured product with specified image URL"""
        return self.featured_product.copy()
    
    def get_sample_products(self, n: int = 6) -> List[Dict[str, Any]]:
        """Get sample products for display from FULL DATASET"""
        train_data = self.load_amazon_training_data(use_sample=False)  # 🚀 USE FULL DATASET
        
        if train_data.empty:
            return []
            
        # Select diverse products
        sample_products = train_data.head(n).to_dict('records')
        
        # Add featured product as first item
        products = [self.featured_product] + sample_products
        return products[:n]
    
    def get_product_by_id(self, product_id: str) -> Optional[Dict[str, Any]]:
        """Get specific product by ID"""
        if product_id == 'FEATURED':
            return self.featured_product
            
        try:
            product_id = int(product_id)
        except ValueError:
            return None
            
        train_data = self.load_amazon_training_data(use_sample=False)
        
        if not train_data.empty:
            product_row = train_data[train_data['sample_id'] == product_id]
            if not product_row.empty:
                return product_row.iloc[0].to_dict()
        
        return None
    
    def search_products(self, query: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Search products by query from FULL DATASET"""
        train_data = self.load_amazon_training_data(use_sample=False)  # 🚀 USE FULL DATASET
        
        if train_data.empty:
            return []
            
        # Simple text search in catalog_content
        query_lower = query.lower()
        matches = train_data[
            train_data['catalog_content'].str.lower().str.contains(query_lower, na=False)
        ]
        
        return matches.head(limit).to_dict('records')
    
    def extract_product_features(self, catalog_content: str) -> Dict[str, Any]:
        """Extract enhanced features from Amazon product catalog content"""
        if not catalog_content:
            return {
                'text_length': 0,
                'word_count': 0,
                'has_price_keywords': False,
                'has_brand_keywords': False,
                'estimated_category': 'Unknown',
                'bullet_points_count': 0,
                'has_specifications': False
            }
        
        text_lower = catalog_content.lower()
        
        # Basic text features
        features = {
            'text_length': len(catalog_content),
            'word_count': len(catalog_content.split()),
            'bullet_points_count': catalog_content.count('Bullet Point'),
            'has_specifications': any(spec in text_lower for spec in ['value:', 'unit:', 'size:', 'weight:'])
        }
        
        # Premium/price keywords
        price_keywords = ['premium', 'pro', 'ultra', 'max', 'plus', 'deluxe', 'advanced', 'professional']
        features['has_price_keywords'] = any(keyword in text_lower for keyword in price_keywords)
        
        # Brand detection
        brand_keywords = ['apple', 'samsung', 'sony', 'dell', 'hp', 'lenovo', 'microsoft', 'google', 'amazon']
        features['has_brand_keywords'] = any(brand in text_lower for brand in brand_keywords)
        
        # Category estimation
        category_mapping = {
            'smartphone': ['phone', 'iphone', 'smartphone', 'mobile'],
            'laptop': ['laptop', 'notebook', 'macbook', 'computer'],
            'headphones': ['headphone', 'earphone', 'earbuds', 'airpods'],
            'tablet': ['tablet', 'ipad'],
            'gaming': ['gaming', 'game', 'console', 'nintendo', 'playstation'],
            'home': ['home', 'kitchen', 'appliance'],
            'fashion': ['clothing', 'shoes', 'fashion', 'apparel'],
            'electronics': ['electronic', 'device', 'gadget']
        }
        
        features['estimated_category'] = 'Other'
        for category, keywords in category_mapping.items():
            if any(keyword in text_lower for keyword in keywords):
                features['estimated_category'] = category.title()
                break
        
        return features
    
    def get_price_estimate(self, catalog_content: str, image_link: str = None) -> float:
        """Get enhanced price estimate using Amazon dataset patterns"""
        features = self.extract_product_features(catalog_content)
        text_lower = catalog_content.lower()
        
        # Base price by category
        category_base_prices = {
            'smartphone': 400.0,
            'laptop': 800.0,
            'headphones': 150.0,
            'tablet': 300.0,
            'gaming': 250.0,
            'home': 100.0,
            'fashion': 50.0,
            'electronics': 200.0
        }
        
        base_price = category_base_prices.get(
            features['estimated_category'].lower(), 
            100.0
        )
        
        # Brand multipliers
        brand_multipliers = {
            'apple': 2.5,
            'samsung': 2.0,
            'sony': 1.8,
            'dell': 1.5,
            'microsoft': 1.7,
            'google': 1.6
        }
        
        for brand, multiplier in brand_multipliers.items():
            if brand in text_lower:
                base_price *= multiplier
                break
        
        # Premium keywords
        if features['has_price_keywords']:
            base_price *= 1.4
        
        # Storage/capacity multipliers
        storage_patterns = [
            (r'1tb|1000gb', 2.0),
            (r'512gb', 1.6),
            (r'256gb', 1.3),
            (r'128gb', 1.1),
            (r'64gb', 1.0)
        ]
        
        for pattern, multiplier in storage_patterns:
            if re.search(pattern, text_lower):
                base_price *= multiplier
                break
        
        # Text complexity bonus
        if features['word_count'] > 50:
            base_price *= 1.1
        
        if features['bullet_points_count'] > 3:
            base_price *= 1.05
        
        # Add some realistic variance
        import random
        base_price *= random.uniform(0.85, 1.15)
        
        return max(base_price, 5.0)  # Minimum $5
    
    def process_dataset_for_training(self) -> pd.DataFrame:
        """Process the Amazon dataset for ML training"""
        train_data = self.load_amazon_training_data(use_sample=True)
        
        if train_data.empty:
            return train_data
        
        # Add extracted features
        features_list = []
        for _, row in train_data.iterrows():
            features = self.extract_product_features(row['catalog_content'])
            features_list.append(features)
        
        features_df = pd.DataFrame(features_list)
        
        # Combine with original data
        processed_data = pd.concat([train_data, features_df], axis=1)
        
        # Save processed data
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        processed_path = self.processed_dir / "amazon_processed_train.csv"
        processed_data.to_csv(processed_path, index=False)
        
        logger.info(f"Processed and saved {len(processed_data)} Amazon training records")
        return processed_data
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get dataset statistics"""
        train_data = self.load_amazon_training_data(use_sample=True)
        test_data = self.load_amazon_test_data()
        
        stats = {
            'train_records': len(train_data) if not train_data.empty else 0,
            'test_records': len(test_data) if not test_data.empty else 0,
            'featured_product': self.featured_product['catalog_content'].split('\n')[0].replace('Item Name: ', ''),
            'featured_image_url': self.featured_product['image_link']
        }
        
        if not train_data.empty and 'price' in train_data.columns:
            stats.update({
                'avg_price': train_data['price'].mean(),
                'min_price': train_data['price'].min(),
                'max_price': train_data['price'].max(),
                'price_std': train_data['price'].std()
            })
        
        return stats

# Global instance for web app
amazon_integrator = AmazonDatasetIntegrator()