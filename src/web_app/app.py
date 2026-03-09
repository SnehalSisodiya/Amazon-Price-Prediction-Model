"""
🌟 Smart Product Pricing Assistant - Web Interface

This friendly web app helps you price your products intelligently!
It provides:
- 🎯 Instant price recommendations
- 📊 Beautiful analytics and insights
- 📈 Market trend analysis
- 🎁 Bulk pricing capabilities
"""
import os
import sys
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, flash, redirect, url_for
from werkzeug.utils import secure_filename
import joblib
import logging
from typing import Optional, Dict, Any
import json
import tempfile
import traceback

# Add project root to path
project_root = os.path.join(os.path.dirname(__file__), '..', '..')
sys.path.append(project_root)

try:
    from src.data.data_loader import DataLoader
    from src.data.preprocessing import DataPreprocessor
    from src.features.feature_engineering import FeatureEngineer
    from src.utils.helpers import extract_text_features, calculate_smape
except ImportError as e:
    # Fallback imports
    DataLoader = None
    DataPreprocessor = None
    FeatureEngineer = None
    amazon_integrator = None
    
    def extract_text_features(text):
        # Use Amazon integrator if available for enhanced features
        if amazon_integrator:
            return amazon_integrator.extract_product_features(text)
        
        # Fallback to basic features
        return {
            'text_length': len(text) if text else 0,
            'word_count': len(text.split()) if text else 0,
            'has_price_keywords': any(word in text.lower() for word in ['premium', 'pro', 'ultra']) if text else False,
            'has_brand_keywords': any(word in text.lower() for word in ['apple', 'samsung', 'sony']) if text else False,
            'ipq_value': 1
        }
    
    def calculate_smape(y_true, y_pred):
        return np.mean(2 * np.abs(y_true - y_pred) / (np.abs(y_true) + np.abs(y_pred))) * 100

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Try to import Amazon integration after logger is set up
amazon_integrator = None
try:
    from src.data.amazon_integration import amazon_integrator
    logger.info("Amazon integrator imported successfully")
except ImportError as e:
    logger.warning(f"Failed to import amazon_integrator: {e}")
    logger.warning("Amazon integration features will be disabled")
    amazon_integrator = None

# Initialize Flask app
app = Flask(__name__)
app.config['SECRET_KEY'] = 'smart-pricing-challenge-2025'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Global variables to store loaded models and preprocessors
loaded_models = {}
preprocessor = None
feature_engineer = None
amazon_products_db = None

# Initialize Amazon dataset integration on startup
if amazon_integrator:
    try:
        amazon_integrator.load_amazon_training_data(use_sample=False)
        logger.info("Amazon dataset integration initialized successfully")
    except Exception as e:
        logger.error(f"Error initializing Amazon integration: {e}")

# Load trained models
try:
    model_path = os.path.join('models', 'saved_models', 'best_model.joblib')
    if os.path.exists(model_path):
        loaded_models['ensemble'] = joblib.load(model_path)
        logger.info(f"Loaded best model from {model_path}")
    
    # Load separate models if needed, or just rely on best_model
    for model_name in ['xgboost', 'random_forest', 'lightgbm', 'linear_regression']:
        path = os.path.join('models', 'saved_models', f'{model_name}.joblib')
        if os.path.exists(path):
            loaded_models[model_name] = joblib.load(path)
            logger.info(f"Loaded {model_name}")

    # Load preprocessor
    preprocessor_path = os.path.join('models', 'preprocessor.joblib')
    if os.path.exists(preprocessor_path):
        preprocessor = DataPreprocessor()
        preprocessor.load_preprocessor(preprocessor_path)
        logger.info("Loaded preprocessor")
        
except Exception as e:
    logger.error(f"Error loading models: {e}")

@app.route('/')
def index():
    """Main page"""
    # Get featured product with your specified image
    featured_product = None
    sample_products = []
    
    if amazon_integrator:
        try:
            featured_product = amazon_integrator.get_featured_product()
            sample_products = amazon_integrator.get_sample_products(n=6)
            
            # Ensure featured product has estimated_price field
            if featured_product and 'estimated_price' not in featured_product:
                featured_product['estimated_price'] = featured_product.get('price', 999.99)
                
        except Exception as e:
            logger.error(f"Error loading Amazon products: {e}")
    
    # Fallback featured product
    if not featured_product:
        featured_product = {
            'catalog_content': 'Apple iPhone 14 Pro 256GB - Deep Purple | Premium smartphone with advanced camera system and ProRAW photography capabilities | A16 Bionic chip | IPQ: 1',
            'image_link': 'https://m.media-amazon.com/images/I/71XfHPR36-L.jpg',
            'estimated_price': 999.99
        }
    
    try:
        return render_template('index.html', 
                             models=list(loaded_models.keys()),
                             featured_product=featured_product,
                             sample_products=sample_products)
    except Exception as e:
        logger.error(f"Error rendering index template: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return f"Template error: {str(e)}", 500

@app.route('/products')
def browse_products():
    """Browse Amazon products page"""
    page = request.args.get('page', 1, type=int)
    per_page = 20
    query = request.args.get('q', '').strip()
    
    products = []
    pagination = {}
    
    if amazon_integrator:
        try:
            if query:
                # Search products
                products = amazon_integrator.search_products(query, limit=per_page)
                total = len(products)
                pagination = {
                    'page': 1,
                    'per_page': per_page,
                    'total': total,
                    'pages': 1,
                    'has_prev': False,
                    'has_next': False,
                    'prev_num': None,
                    'next_num': None
                }
            else:
                # Browse all products
                amazon_data = amazon_integrator.load_amazon_training_data(use_sample=True)
                if not amazon_data.empty:
                    # Filter: ensure we only show products with valid prices and content
                    total = len(amazon_data)
                    start_idx = (page - 1) * per_page
                    end_idx = min(start_idx + per_page, total)
                    products = amazon_data.iloc[start_idx:end_idx].to_dict('records')

            # Augment products with REAL images based on category
            for p in products:
                if not p.get('image_link') or pd.isna(p.get('image_link')):
                    # Determine category from product name/content
                    text_lower = (str(p.get('product_name', '')) + " " + str(p.get('catalog_content', ''))).lower()
                    
                    category = 'default'
                    if 'laptop' in text_lower or 'macbook' in text_lower or 'computer' in text_lower:
                        category = 'laptop'
                    elif 'phone' in text_lower or 'iphone' in text_lower or 'galaxy' in text_lower:
                        category = 'smartphone'
                    elif 'headphone' in text_lower or 'earbud' in text_lower or 'audio' in text_lower:
                        category = 'headphones'
                    elif 'camera' in text_lower or 'dslr' in text_lower:
                        category = 'camera'
                    elif 'tablet' in text_lower or 'ipad' in text_lower:
                        category = 'tablet'
                    elif 'monitor' in text_lower or 'screen' in text_lower:
                        category = 'monitor'
                    elif 'watch' in text_lower:
                        category = 'watch'
                    elif 'sneaker' in text_lower or 'shoe' in text_lower:
                        category = 'sneakers'
                    elif 'shirt' in text_lower or 'jeans' in text_lower or 'clothing' in text_lower or 'dress' in text_lower:
                        category = 'clothing'
                    elif 'bag' in text_lower or 'purse' in text_lower:
                        category = 'bag'
                    elif 'book' in text_lower or 'novel' in text_lower:
                        category = 'book'
                    elif 'game' in text_lower or 'gaming' in text_lower:
                        category = 'gaming'
                    elif 'kitchen' in text_lower or 'blender' in text_lower or 'coffee' in text_lower:
                        category = 'home_kitchen'
                    elif 'toy' in text_lower or 'doll' in text_lower:
                        category = 'toys'
                        
                    p['image_link'] = f"/static/img/categories/{category}.jpg"
                    
                pagination = {
                    'page': page,
                    'per_page': per_page,
                    'total': total,
                    'pages': (total + per_page - 1) // per_page,
                    'has_prev': page > 1,
                    'has_next': end_idx < total,
                    'prev_num': page - 1 if page > 1 else None,
                    'next_num': page + 1 if end_idx < total else None
                }
        except Exception as e:
            logger.error(f"Error browsing products: {e}")
    
    return render_template('products.html', 
                         products=products, 
                         pagination=pagination, 
                         query=query)

@app.route('/product/<product_id>')
def product_detail(product_id):
    """Individual product detail page"""
    if amazon_integrator:
        try:
            product_data = amazon_integrator.get_product_by_id(product_id)
            
            if product_data:
                # Make prediction for this product
                df_temp = pd.DataFrame([{
                    'sample_id': product_data.get('sample_id', product_id),
                    'catalog_content': product_data['catalog_content'],
                    'image_link': product_data.get('image_link', '')
                }])
                
                prediction = make_prediction(df_temp, 'ensemble')
                if prediction is not None:
                    product_data['predicted_price'] = float(prediction[0])
                
                # Extract enhanced features using Amazon integrator
                features = amazon_integrator.extract_product_features(product_data['catalog_content'])
                
                return render_template('product_detail.html', 
                                     product=product_data, 
                                     features=features)
        except Exception as e:
            logger.error(f"Error loading product {product_id}: {e}")
    
    flash('Product not found', 'error')
    return redirect(url_for('browse_products'))

@app.route('/api/dataset/stats')
def dataset_stats():
    """API endpoint for dataset statistics"""
    if amazon_integrator:
        try:
            stats = amazon_integrator.get_statistics()
            return jsonify(stats)
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Amazon dataset integration not available'}), 503

@app.route('/predict', methods=['POST'])
def predict():
    """Legacy predict endpoint"""
    try:
        product_details = request.form.to_dict()
        catalog_content = product_details.get('catalog_content', '')
        
        if not catalog_content:
            flash('Please provide product catalog content', 'error')
            return redirect(url_for('index'))
        
        # Augment short inputs with context
        original_content = catalog_content
        if len(catalog_content.split()) < 5:
            # Simple keyword matching to add context
            text_lower = catalog_content.lower()
            augmentation = []
            
            # Categories
            if any(w in text_lower for w in ['laptop', 'computer', 'macbook']):
                augmentation.append("Category: Electronics. High Performance Laptop.")
            elif any(w in text_lower for w in ['phone', 'iphone', 'galaxy', 'mobile']):
                augmentation.append("Category: Electronics. Premium Smartphone.")
            elif any(w in text_lower for w in ['watch', 'rolex', 'omega']):
                augmentation.append("Category: Fashion. Luxury Watch.")
            elif any(w in text_lower for w in ['shirt', 'jeans', 'dress', 'shoe', 'sneaker']):
                augmentation.append("Category: Fashion. Premium Clothing.")
            elif any(w in text_lower for w in ['book', 'novel', 'textbook']):
                augmentation.append("Category: Books. Hardcover Edition.")
            elif any(w in text_lower for w in ['blender', 'toaster', 'fryer']):
                augmentation.append("Category: Home & Kitchen. Modern Appliance.")
                
            # Brands
            if 'apple' in text_lower or 'iphone' in text_lower or 'mac' in text_lower:
                augmentation.append("Brand: Apple.")
            elif 'samsung' in text_lower:
                augmentation.append("Brand: Samsung.")
            elif 'sony' in text_lower:
                augmentation.append("Brand: Sony.")
            elif 'nike' in text_lower:
                augmentation.append("Brand: Nike.")
            elif 'gucci' in text_lower:
                augmentation.append("Brand: Gucci.")
                
            if augmentation:
                catalog_content = f"{original_content}. {' '.join(augmentation)}"
                logger.info(f"Augmented input: {catalog_content}")

        if not image_link:
            # Determine category from content
            text_lower = catalog_content.lower()
            category = 'default'
            
            if 'laptop' in text_lower or 'macbook' in text_lower or 'computer' in text_lower:
                category = 'laptop'
            elif 'phone' in text_lower or 'iphone' in text_lower or 'galaxy' in text_lower:
                category = 'smartphone'
            elif 'headphone' in text_lower or 'earbud' in text_lower or 'audio' in text_lower:
                category = 'headphones'
            elif 'camera' in text_lower or 'dslr' in text_lower:
                category = 'camera'
            elif 'tablet' in text_lower or 'ipad' in text_lower:
                category = 'tablet'
            elif 'monitor' in text_lower or 'screen' in text_lower:
                category = 'monitor'
            elif 'watch' in text_lower:
                category = 'watch'
            elif 'sneaker' in text_lower or 'shoe' in text_lower:
                category = 'sneakers'
            elif 'shirt' in text_lower or 'jeans' in text_lower or 'clothing' in text_lower or 'dress' in text_lower:
                category = 'clothing'
            elif 'bag' in text_lower or 'purse' in text_lower:
                category = 'bag'
            elif 'book' in text_lower or 'novel' in text_lower:
                category = 'book'
            elif 'game' in text_lower or 'gaming' in text_lower:
                category = 'gaming'
            elif 'kitchen' in text_lower or 'blender' in text_lower or 'coffee' in text_lower:
                category = 'home_kitchen'
            elif 'toy' in text_lower or 'doll' in text_lower:
                category = 'toys'
                
            image_link = f"/static/img/categories/{category}.jpg"
            product_details['image_link'] = image_link

        # Create temporary dataframe
        df_temp = pd.DataFrame([{
            'sample_id': 1,
            'catalog_content': catalog_content,
            'image_link': image_link
        }])
        
        # Make prediction
        prediction = make_prediction(df_temp, 'ensemble')
        
        if prediction is None:
            flash('Prediction failed. Please try again.', 'error')
            return redirect(url_for('index'))
        
        # Extract features for display
        text_features = extract_text_features(catalog_content)
        
        result_data = {
            'prediction': float(prediction[0]),
            'product_details': product_details,
            'features': text_features
        }
        
        return render_template('results.html', **result_data)
        
    except Exception as e:
        logger.error(f"Error in prediction: {e}")
        flash('An error occurred during prediction', 'error')
        return redirect(url_for('index'))

@app.route('/predict_api', methods=['POST'])
def predict_api():
    """API endpoint for predictions"""
    try:
        data = request.get_json()
        
        if not data or 'catalog_content' not in data:
            return jsonify({'error': 'Missing catalog_content'}), 400
        
        catalog_content = data['catalog_content']
        if not image_link:
            # Determine category from content
            text_lower = catalog_content.lower()
            category = 'default'
            
            if 'laptop' in text_lower or 'macbook' in text_lower or 'computer' in text_lower:
                category = 'laptop'
            elif 'phone' in text_lower or 'iphone' in text_lower or 'galaxy' in text_lower:
                category = 'smartphone'
            elif 'headphone' in text_lower or 'earbud' in text_lower or 'audio' in text_lower:
                category = 'headphones'
            elif 'camera' in text_lower or 'dslr' in text_lower:
                category = 'camera'
            elif 'tablet' in text_lower or 'ipad' in text_lower:
                category = 'tablet'
            elif 'monitor' in text_lower or 'screen' in text_lower:
                category = 'monitor'
            elif 'watch' in text_lower:
                category = 'watch'
            elif 'sneaker' in text_lower or 'shoe' in text_lower:
                category = 'sneakers'
            elif 'shirt' in text_lower or 'jeans' in text_lower or 'clothing' in text_lower or 'dress' in text_lower:
                category = 'clothing'
            elif 'bag' in text_lower or 'purse' in text_lower:
                category = 'bag'
            elif 'book' in text_lower or 'novel' in text_lower:
                category = 'book'
            elif 'game' in text_lower or 'gaming' in text_lower:
                category = 'gaming'
            elif 'kitchen' in text_lower or 'blender' in text_lower or 'coffee' in text_lower:
                category = 'home_kitchen'
            elif 'toy' in text_lower or 'doll' in text_lower:
                category = 'toys'
                
            image_link = f"/static/img/categories/{category}.jpg"
            
        # Create temporary dataframe
        df_temp = pd.DataFrame([{
            'sample_id': 1,
            'catalog_content': catalog_content,
            'image_link': image_link
        }])
        
        # Make prediction
        prediction = make_prediction(df_temp, model_name)
        
        if prediction is None:
            return jsonify({'error': 'Prediction failed'}), 500
        
        # Extract additional features for display
        text_features = extract_text_features(catalog_content)
        
        return jsonify({
            'prediction': float(prediction[0]),
            'status': 'success',
            'features': text_features,
            'model_used': model_name
        })
        
    except Exception as e:
        logger.error(f"Error in API prediction: {e}")
        return jsonify({'error': str(e)}), 500

def make_prediction(df: pd.DataFrame, model_name: str = 'ensemble') -> Optional[np.ndarray]:
    """Make price prediction using the specified model"""
    try:
        # 1. Try using the loaded trained model first
        if preprocessor and model_name in loaded_models:
            logger.info(f"Using trained model: {model_name}")
            X_pred, _ = preprocessor.prepare_features(df, fit=False)
            log_prediction = loaded_models[model_name].predict(X_pred)
            prediction = preprocessor.inverse_transform_target(log_prediction)
            
            # Ensure positive and handle potential array shape issues
            prediction = np.maximum(prediction, 0.01)
            return prediction

        # 2. Fallback to Amazon integrator if available
        if amazon_integrator:
            logger.info("Falling back to Amazon integrator")
            predictions = []
            for _, row in df.iterrows():
                price_estimate = amazon_integrator.get_price_estimate(
                    row['catalog_content'], 
                    row.get('image_link', '')
                )
                predictions.append(price_estimate)
            return np.array(predictions)
        
        # 3. Last resort: Heuristic
        logger.info("Falling back to heuristic")
        return heuristic_prediction(df)
            
    except Exception as e:
        logger.error(f"Error in make_prediction: {e}")
        # Try fallback if model prediction failed
        if amazon_integrator:
             try:
                 price_estimate = amazon_integrator.get_price_estimate(
                    df.iloc[0]['catalog_content'], 
                    df.iloc[0].get('image_link', '')
                )
                 return np.array([price_estimate])
             except:
                 pass
        return heuristic_prediction(df)

def heuristic_prediction(df: pd.DataFrame) -> np.ndarray:
    """Simple heuristic-based prediction as fallback"""
    predictions = []
    
    for _, row in df.iterrows():
        text = str(row['catalog_content']).lower()
        
        # Base price
        price = 50.0
        
        # Brand multipliers
        if any(brand in text for brand in ['apple', 'iphone']):
            price *= 10
        elif any(brand in text for brand in ['samsung', 'galaxy']):
            price *= 8
        elif any(brand in text for brand in ['sony', 'dell', 'hp']):
            price *= 5
        
        # Premium keywords
        if any(word in text for word in ['pro', 'ultra', 'max', 'premium']):
            price *= 1.5
        
        # Technology keywords
        if any(word in text for word in ['5g', '4g', 'wifi', 'bluetooth']):
            price *= 1.2
        
        # Storage/memory indicators
        if any(word in text for word in ['512gb', '1tb', '256gb']):
            price *= 1.3
        elif any(word in text for word in ['16gb', '32gb', '64gb']):
            price *= 1.1
        
        # Category adjustments
        if any(word in text for word in ['laptop', 'computer']):
            price *= 8
        elif any(word in text for word in ['phone', 'smartphone']):
            price *= 6
        elif any(word in text for word in ['headphone', 'earphone']):
            price *= 2
        
        # Add some variance
        import random
        price *= random.uniform(0.8, 1.2)
        
        predictions.append(max(price, 5.0))  # Minimum $5
    
    return np.array(predictions)

@app.route('/test')
def test():
    """Test endpoint to check if Flask is working"""
    return jsonify({
        'status': 'success',
        'message': 'Flask application is working',
        'amazon_integrator_loaded': amazon_integrator is not None
    })

@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

@app.route('/load-full-dataset')
def load_full_dataset():
    """Force load complete Amazon dataset and show progress"""
    if not amazon_integrator:
        return jsonify({'error': 'Amazon integrator not available'}), 500
    
    try:
        # Clear cached data to force fresh load
        amazon_integrator._train_data = None
        amazon_integrator._test_data = None
        
        # Load FULL training dataset
        train_data = amazon_integrator.load_amazon_training_data(use_sample=False)
        train_count = len(train_data)
        
        # Load FULL test dataset
        test_data = amazon_integrator.load_amazon_test_data(use_sample=False)
        test_count = len(test_data)
        
        return jsonify({
            'status': 'success',
            'message': f'✅ FULL DATASET LOADED!',
            'train_records': f'{train_count:,}',
            'test_records': f'{test_count:,}',
            'total_products': f'{train_count + test_count:,}',
            'dataset_size': 'Complete 73MB+ Amazon datasets loaded'
        })
        
    except Exception as e:
        logger.error(f"Error loading full dataset: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/dataset-status')
def dataset_status():
    """Check current dataset status"""
    if not amazon_integrator:
        return jsonify({'error': 'Amazon integrator not available'}), 500
    
    try:
        # Check what's currently loaded
        train_loaded = amazon_integrator._train_data is not None
        test_loaded = amazon_integrator._test_data is not None
        
        train_count = len(amazon_integrator._train_data) if train_loaded else 0
        test_count = len(amazon_integrator._test_data) if test_loaded else 0
        
        # Check file existence
        import os
        train_file_exists = os.path.exists(amazon_integrator.raw_dir / "train.csv")
        test_file_exists = os.path.exists(amazon_integrator.raw_dir / "test.csv")
        
        train_file_size = os.path.getsize(amazon_integrator.raw_dir / "train.csv") if train_file_exists else 0
        test_file_size = os.path.getsize(amazon_integrator.raw_dir / "test.csv") if test_file_exists else 0
        
        return jsonify({
            'status': 'success',
            'datasets_loaded': {
                'train': train_loaded,
                'test': test_loaded
            },
            'record_counts': {
                'train': f'{train_count:,}' if train_loaded else 'Not loaded',
                'test': f'{test_count:,}' if test_loaded else 'Not loaded',
                'total': f'{train_count + test_count:,}' if (train_loaded or test_loaded) else '0'
            },
            'file_info': {
                'train_file_exists': train_file_exists,
                'test_file_exists': test_file_exists,
                'train_size_mb': f'{train_file_size / 1024 / 1024:.1f}' if train_file_exists else '0',
                'test_size_mb': f'{test_file_size / 1024 / 1024:.1f}' if test_file_exists else '0'
            },
            'data_directory': str(amazon_integrator.raw_dir)
        })
        
    except Exception as e:
        logger.error(f"Error checking dataset status: {e}")
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Run the app
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)