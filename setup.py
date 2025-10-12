from setuptools import setup, find_packages

setup(
    name='smart-product-pricing-challenge-2025',
    version='0.1.0',
    author='Your Name',
    author_email='your.email@example.com',
    description='A project for analyzing product details and predicting optimal prices.',
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    install_requires=[
        'pandas',
        'numpy',
        'scikit-learn',
        'flask',
        'matplotlib',
        'seaborn',
        'jupyter',
        'pyyaml',
    ],
    entry_points={
        'console_scripts': [
            'run-app=web_app.app:main',  # Assuming you have a main function in app.py
        ],
    },
)