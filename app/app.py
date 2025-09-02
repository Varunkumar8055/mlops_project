# Flask API for Model inference

# app/app.py

from flask import Flask, request, jsonify
import numpy as np
import pickle

with open('app/diabetes_model.pkl', 'rb') as f: # rb read binary file
    scaler , model = pickle.load(f) # scaler becasue we used that in training

app = Flask(__name__)

@app.route('/') 
def home():
    return 'welcome to diabetes prediction API'

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    features = np.array(data['features']).reshape(1, -1)
    features = scaler.transform(features)
    prediction = model.predict(features)
    return jsonify({'prediction': int(prediction[0])})


if __name__ == '__main__':
    app.run(host = '0.0.0.0', port = 8000, debug = True)
