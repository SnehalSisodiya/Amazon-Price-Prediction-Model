import os
import requests
from pathlib import Path
import sys

# Setup paths
project_root = Path(__file__).parent.parent
static_img_dir = project_root / 'src' / 'web_app' / 'static' / 'img' / 'categories'
static_img_dir.mkdir(parents=True, exist_ok=True)

# Map categories to Unsplash Source URLs (using specific keywords/IDs for consistency)
# Using unsplash source for randomness or specific IDs if possible, but keywords work for demo
image_sources = {
    'laptop': 'https://images.unsplash.com/photo-1496181133206-80ce9b88a853?w=600&q=80',
    'smartphone': 'https://images.unsplash.com/photo-1511707171634-5f897ff02aa9?w=600&q=80',
    'headphones': 'https://images.unsplash.com/photo-1505740420928-5e560c06d30e?w=600&q=80',
    'camera': 'https://images.unsplash.com/photo-1516035069371-29a1b244cc32?w=600&q=80',
    'tablet': 'https://images.unsplash.com/photo-1544244015-0df4b3ffc6b0?w=600&q=80',
    'monitor': 'https://images.unsplash.com/photo-1527443224154-c4a3942d3acf?w=600&q=80',
    'watch': 'https://images.unsplash.com/photo-1524805444758-089113d48a6d?w=600&q=80',
    'sneakers': 'https://images.unsplash.com/photo-1542291026-7eec264c27ff?w=600&q=80',
    'clothing': 'https://images.unsplash.com/photo-1523381210434-271e8be1f52b?w=600&q=80',
    'bag': 'https://images.unsplash.com/photo-1553062407-98eeb64c6a62?w=600&q=80',
    'book': 'https://images.unsplash.com/photo-1544947950-fa07a98d237f?w=600&q=80',
    'gaming': 'https://images.unsplash.com/photo-1542751371-adc38448a05e?w=600&q=80',
    'home_kitchen': 'https://images.unsplash.com/photo-1556911220-e15b29be8c8f?w=600&q=80',
    'toys': 'https://images.unsplash.com/photo-1566576912902-1dcd2366971c?w=600&q=80',
    'default': 'https://images.unsplash.com/photo-1526304640152-d4619684e484?w=600&q=80'
}

def download_image(url, name):
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            file_path = static_img_dir / f"{name}.jpg"
            with open(file_path, 'wb') as f:
                f.write(response.content)
            print(f"Downloaded: {name}.jpg")
        else:
            print(f"Failed to download {name}: Status {response.status_code}")
    except Exception as e:
        print(f"Error downloading {name}: {e}")

def main():
    print(f"Downloading images to {static_img_dir}...")
    for name, url in image_sources.items():
        if not (static_img_dir / f"{name}.jpg").exists():
            download_image(url, name)
        else:
            print(f"Skipping {name}.jpg (already exists)")
    print("Download complete!")

if __name__ == "__main__":
    main()
