#!/usr/bin/env python3
"""
Amazon Dataset Integration Demo
Demonstrates the integration of Amazon dataset with your product pricing system
"""
import sys
import os

# Add project root to path
project_root = os.path.join(os.path.dirname(__file__), '..')
sys.path.append(project_root)

from src.data.amazon_integration import amazon_integrator

def main():
    """Demo the Amazon dataset integration"""
    print("=" * 80)
    print("AMAZON DATASET INTEGRATION DEMO")
    print("Smart Product Pricing Challenge 2025")
    print("=" * 80)
    
    # Show dataset statistics
    print("\n📊 Dataset Statistics:")
    print("-" * 40)
    try:
        stats = amazon_integrator.get_statistics()
        for key, value in stats.items():
            if isinstance(value, float):
                print(f"{key.replace('_', ' ').title()}: ${value:.2f}")
            else:
                print(f"{key.replace('_', ' ').title()}: {value}")
    except Exception as e:
        print(f"Error loading statistics: {e}")
    
    # Show featured product with your specified image URL
    print(f"\n⭐ Featured Product (Your Specified Image):")
    print("-" * 50)
    try:
        featured = amazon_integrator.get_featured_product()
        print(f"Product: {featured['catalog_content'].split(chr(10))[0].replace('Item Name: ', '')}")
        print(f"Image URL: {featured['image_link']}")
        print(f"Estimated Price: ${featured['price']:.2f}")
        
        # Extract features
        features = amazon_integrator.extract_product_features(featured['catalog_content'])
        print(f"Category: {features['estimated_category']}")
        print(f"Text Length: {features['text_length']} characters")
        print(f"Word Count: {features['word_count']} words")
        print(f"Has Premium Keywords: {'Yes' if features['has_price_keywords'] else 'No'}")
        print(f"Has Brand Keywords: {'Yes' if features['has_brand_keywords'] else 'No'}")
        
    except Exception as e:
        print(f"Error loading featured product: {e}")
    
    # Show sample products from Amazon dataset
    print(f"\n🛍️ Sample Amazon Products:")
    print("-" * 40)
    try:
        samples = amazon_integrator.get_sample_products(n=5)
        for i, product in enumerate(samples[1:], 1):  # Skip featured product
            item_name = product['catalog_content'].split('\n')[0].replace('Item Name: ', '')
            price = product.get('price', 'N/A')
            price_str = f"${price:.2f}" if isinstance(price, (int, float)) else str(price)
            
            print(f"{i}. {item_name[:60]}{'...' if len(item_name) > 60 else ''}")
            print(f"   ID: {product['sample_id']} | Price: {price_str}")
            
            if product.get('image_link'):
                print(f"   Image: {product['image_link'][:60]}{'...' if len(product['image_link']) > 60 else ''}")
            print()
    except Exception as e:
        print(f"Error loading sample products: {e}")
    
    # Demo price prediction
    print(f"\n🔮 Price Prediction Demo:")
    print("-" * 30)
    
    test_products = [
        "Apple iPhone 14 Pro 256GB - Deep Purple | Premium smartphone with advanced camera system | IPQ: 1",
        "Samsung Galaxy S23 Ultra 512GB - Phantom Black | Flagship Android phone with S Pen | IPQ: 1",
        "Dell XPS 13 Laptop - Intel Core i7, 16GB RAM, 512GB SSD | Ultra-portable laptop | IPQ: 1",
        "Sony WH-1000XM5 Wireless Noise Canceling Headphones - Black | Premium audio experience | IPQ: 1"
    ]
    
    for i, product_desc in enumerate(test_products, 1):
        try:
            # Extract features
            features = amazon_integrator.extract_product_features(product_desc)
            
            # Get price estimate
            price_estimate = amazon_integrator.get_price_estimate(product_desc, 
                                                                "https://m.media-amazon.com/images/I/71XfHPR36-L.jpg")
            
            print(f"{i}. {product_desc.split('|')[0]}")
            print(f"   Category: {features['estimated_category']}")
            print(f"   Estimated Price: ${price_estimate:.2f}")
            print(f"   Premium Features: {'Yes' if features['has_price_keywords'] else 'No'}")
            print()
            
        except Exception as e:
            print(f"   Error predicting price: {e}")
    
    # Search demo
    print(f"\n🔍 Search Demo:")
    print("-" * 20)
    search_terms = ["iPhone", "laptop", "headphone"]
    
    for term in search_terms:
        try:
            results = amazon_integrator.search_products(term, limit=3)
            print(f"\nSearch: '{term}' - Found {len(results)} products:")
            
            for result in results:
                item_name = result['catalog_content'].split('\n')[0].replace('Item Name: ', '')
                print(f"  • {item_name[:50]}{'...' if len(item_name) > 50 else ''}")
                
        except Exception as e:
            print(f"  Error searching for '{term}': {e}")
    
    print(f"\n" + "=" * 80)
    print("Integration Complete! Your Amazon dataset is now integrated with:")
    print("• Your specified product image URL: https://m.media-amazon.com/images/I/71XfHPR36-L.jpg")
    print("• Enhanced feature extraction from Amazon product descriptions")
    print("• Smart price prediction based on product categories and brands")
    print("• Web interface for browsing and predicting prices")
    print("• Search functionality across the product database")
    print("\nTo start the web application, run:")
    print("  python src/web_app/app.py")
    print("=" * 80)

if __name__ == "__main__":
    main()