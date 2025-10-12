import pytest
from src.features.feature_engineering import create_features
from src.features.feature_selection import select_features

def test_create_features():
    # Sample input data
    input_data = {
        'feature1': [1, 2, 3],
        'feature2': [4, 5, 6]
    }
    
    # Expected output data after feature creation
    expected_output = {
        'feature1': [1, 2, 3],
        'feature2': [4, 5, 6],
        'new_feature': [5, 7, 9]  # Example of a new feature created
    }
    
    # Call the function to create features
    output_data = create_features(input_data)
    
    # Assert that the output matches the expected output
    assert output_data == expected_output

def test_select_features():
    # Sample input data
    input_data = {
        'feature1': [1, 2, 3],
        'feature2': [4, 5, 6],
        'feature3': [7, 8, 9]
    }
    
    # Sample target variable
    target = [0, 1, 0]
    
    # Expected selected features
    expected_selected_features = ['feature1', 'feature2']  # Example of selected features
    
    # Call the function to select features
    selected_features = select_features(input_data, target)
    
    # Assert that the selected features match the expected features
    assert selected_features == expected_selected_features