import unittest
from src.data.data_loader import load_data
from src.data.preprocessing import preprocess_data

class TestDataFunctions(unittest.TestCase):

    def setUp(self):
        self.train_data_path = 'data/processed/train.csv'
        self.test_data_path = 'data/processed/test.csv'
        self.raw_data_path = 'data/raw/sample_data.csv'

    def test_load_data(self):
        train_data = load_data(self.train_data_path)
        test_data = load_data(self.test_data_path)
        self.assertIsNotNone(train_data)
        self.assertIsNotNone(test_data)
        self.assertGreater(len(train_data), 0)
        self.assertGreater(len(test_data), 0)

    def test_preprocess_data(self):
        raw_data = load_data(self.raw_data_path)
        processed_data = preprocess_data(raw_data)
        self.assertIsNotNone(processed_data)
        self.assertGreater(len(processed_data), 0)
        self.assertIn('price', processed_data.columns)
        self.assertTrue(processed_data['price'].notnull().all())

if __name__ == '__main__':
    unittest.main()