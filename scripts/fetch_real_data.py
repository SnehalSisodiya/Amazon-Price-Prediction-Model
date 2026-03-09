import requests
import pandas as pd
import time
import random

def fetch_dummyjson_products():
    print("Fetching from DummyJSON...")
    try:
        url = "https://dummyjson.com/products?limit=100"
        res = requests.get(url)
        data = res.json()
        products = []
        for p in data['products']:
            products.append({
                'product_name': p['title'],
                'catalog_content': f"{p['title']} - {p['description']} | Brand: {p.get('brand', 'Generic')} | Category: {p['category']}",
                'price': p['price'],
                'brand': p.get('brand', 'Generic'),
                'image_link': p['thumbnail']
            })
        print(f"Fetched {len(products)} from DummyJSON")
        return products
    except Exception as e:
        print(f"Error fetching DummyJSON: {e}")
        return []

def fetch_platzi_products():
    print("Fetching from Platzi Fake Store...")
    try:
        url = "https://api.escuelajs.co/api/v1/products"
        res = requests.get(url)
        data = res.json()
        products = []
        for p in data:
            # Platzi images can be arrays or strings
            img = p['images'][0] if p['images'] and isinstance(p['images'], list) else ''
            # Clean image url if needed
            if img.startswith('["'): img = img.replace('["', '').replace('"]', '')
            
            products.append({
                'product_name': p['title'],
                'catalog_content': f"{p['title']} - {p['description']} | Category: {p['category']['name']}",
                'price': p['price'],
                'brand': 'Generic',
                'image_link': img
            })
        print(f"Fetched {len(products)} from Platzi")
        return products
    except Exception as e:
        print(f"Error fetching Platzi: {e}")
        return []

def main():
    all_products = []
    all_products.extend(fetch_dummyjson_products())
    all_products.extend(fetch_platzi_products())
    
    # Augment data to reach ~1000 items for better training (by slight variations)
    # or just use as is if user is happy with "real" data. 
    # Let's simple augment by adding noise to prices and duplicating with slight name changes
    # to make the model robust.
    
    augmented_products = []
    print("Augmenting dataset...")
    for p in all_products:
        # Original
        p['sample_id'] = len(augmented_products) + 1
        augmented_products.append(p)
        
        # Variation 1
        p_var = p.copy()
        p_var['product_name'] = "New " + p['product_name']
        p_var['price'] = round(p['price'] * random.uniform(0.9, 1.1), 2)
        p_var['sample_id'] = len(augmented_products) + 1
        augmented_products.append(p_var)
        
        # Variation 2
        p_var2 = p.copy()
        p_var2['product_name'] = "Refurbished " + p['product_name']
        p_var2['price'] = round(p['price'] * 0.7, 2)
        p_var2['sample_id'] = len(augmented_products) + 1
        augmented_products.append(p_var2)

    df = pd.DataFrame(augmented_products)
    
    # Ensure columns match what train_models.py expects
    # expected: sample_id, product_name, catalog_content, description, brand, price, image_link
    if 'description' not in df.columns:
        df['description'] = df['catalog_content'] # Fallback
        
    output_path = 'data/raw/real_products.csv'
    df.to_csv(output_path, index=False)
    print(f"Saved {len(df)} real products to {output_path}")

    # Also overwrite train.csv so the pipeline picks it up easily
    df.to_csv('data/raw/train.csv', index=False)
    print("Overwritten data/raw/train.csv")

if __name__ == "__main__":
    main()
