from flask import Flask, render_template, request, jsonify
from src.data.data_loader import load_data
from src.models.regression_models import LinearRegressionModel
from src.features.feature_engineering import create_features

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    features = create_features(data)
    model = LinearRegressionModel()
    prediction = model.predict(features)
    return jsonify({'predicted_price': prediction})

if __name__ == '__main__':
    app.run(debug=True)