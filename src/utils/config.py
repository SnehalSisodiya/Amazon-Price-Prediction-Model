# Configuration settings for the Smart Product Pricing Challenge 2025

import os

class Config:
    DEBUG = True
    TESTING = False
    SECRET_KEY = os.environ.get('SECRET_KEY', 'your_secret_key_here')
    
    # Database configuration
    DATABASE_URI = os.environ.get('DATABASE_URI', 'sqlite:///data.db')
    
    # Model configuration
    MODEL_PATH = os.environ.get('MODEL_PATH', 'models/saved_models/')
    
    # Data configuration
    RAW_DATA_PATH = os.environ.get('RAW_DATA_PATH', 'data/raw/')
    PROCESSED_DATA_PATH = os.environ.get('PROCESSED_DATA_PATH', 'data/processed/')
    
    # Logging configuration
    LOGGING_LEVEL = os.environ.get('LOGGING_LEVEL', 'INFO')
    
    # Other configurations
    MAX_FEATURES = 1000
    RANDOM_SEED = 42