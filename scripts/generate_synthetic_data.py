import pandas as pd
import numpy as np
import random
import os
from pathlib import Path
import sys

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

def generate_synthetic_data(num_samples=10000, output_dir='data/raw', filename='train.csv'):
    output_dir = project_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extended Categories and Brands
    categories = {
        'Electronics': {
            'brands': ['Apple', 'Samsung', 'Sony', 'Dell', 'HP', 'Lenovo', 'Asus', 'Canon'],
            'products': ['Laptop', 'Smartphone', 'Headphones', 'Camera', 'Tablet', 'Monitor'],
            'base_price': (50, 2000)
        },
        'Home & Kitchen': {
            'brands': ['Philips', 'Dyson', 'LG', 'Samsung', 'KitchenAid', 'Nespresso', 'Instant Pot'],
            'products': ['Blender', 'Vacuum Cleaner', 'Coffee Maker', 'Air Fryer', 'Microwave', 'Toaster'],
            'base_price': (30, 500)
        },
        'Fashion': {
            'brands': ['Nike', 'Adidas', 'Zara', 'H&M', 'Levi\'s', 'Gucci', 'Prada'],
            'products': ['T-Shirt', 'Jeans', 'Sneakers', 'Jacket', 'Dress', 'Watch', 'Bag'],
            'base_price': (15, 300)
        },
        'Books': {
            'brands': ['Penguin', 'HarperCollins', 'Pearson', 'O\'Reilly', 'Scholastic'],
            'products': ['Novel', 'Textbook', 'Cookbook', 'Biography', 'Comic'],
            'base_price': (10, 100)
        },
        'Toys': {
            'brands': ['Lego', 'Mattel', 'Hasbro', 'Nerf', 'Barbie', 'Hot Wheels'],
            'products': ['Action Figure', 'Board Game', 'Building Set', 'Doll', 'Puzzle'],
            'base_price': (10, 150)
        }
    }
    
    premium_keywords = ['Pro', 'Max', 'Ultra', 'Premium', 'Elite', 'Limited Edition', 'Luxury']
    tech_keywords = ['Wireless', 'Bluetooth', '5G', 'Smart', 'AI', '4K', 'Touchscreen']
    
    data = []
    
    for i in range(num_samples):
        # Pick a random category
        cat_name = random.choice(list(categories.keys()))
        cat_data = categories[cat_name]
        
        brand = random.choice(cat_data['brands'])
        product_type = random.choice(cat_data['products'])
        
        # Determine product attributes
        is_premium = random.random() > 0.7
        is_tech = (cat_name == 'Electronics' or cat_name == 'Home & Kitchen') and random.random() > 0.4
        
        # Construct Name
        name_parts = [brand, product_type]
        if is_premium:
            name_parts.append(random.choice(premium_keywords))
            
        # Base Price Logic
        min_p, max_p = cat_data['base_price']
        base_price = random.uniform(min_p, max_p)
        
        # Apply Multipliers (Determin istic logic for model to learn)
        if brand in ['Apple', 'Dyson', 'Gucci', 'Lego']:
            base_price *= 2.0
        if is_premium:
            base_price *= 1.8
        
        description_parts = [f"This {product_type} from {brand} creates a great experience."]
        
        if is_tech:
            tech_kw = random.choice(tech_keywords)
            name_parts.append(tech_kw)
            description_parts.append(f"Features advanced {tech_kw} technology.")
            base_price *= 1.3
            
        name_parts.append(f"Model-{random.randint(100, 999)}")
        product_name = " ".join(name_parts)
        
        # Final Price with small random noise
        price = base_price * random.uniform(0.95, 1.05)
        price = round(max(5.0, price), 2)
        
        # Catalog Content
        ipq = random.randint(1, 10) if cat_name in ['Home & Kitchen', 'Fashion'] else 1
        catalog_content = f"{product_name}. {' '.join(description_parts)} Category: {cat_name}. IPQ: {ipq}"
        
        # Image Link
        encoded_name = product_name.replace(" ", "+")
        image_link = f"https://via.placeholder.com/300x300.png?text={encoded_name}"
        
        sample = {
            'sample_id': i + 100000 if 'test' in filename else i,
            'product_name': product_name,
            'catalog_content': catalog_content,
            'description': " ".join(description_parts),
            'brand': brand,
            'price': price,
            'image_link': image_link
        }
        
        if 'test' in filename:
             del sample['price']
        
        data.append(sample)
    
    df = pd.DataFrame(data)
    output_path = output_dir / filename
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} samples ({filename}) with rich categories")

if __name__ == "__main__":
    generate_synthetic_data(10000, 'data/raw', 'train.csv')
    generate_synthetic_data(2000, 'data/raw', 'test.csv')
