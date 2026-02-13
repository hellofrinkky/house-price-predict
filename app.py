from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load model
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    features = np.array([[
        float(data['size']),
        int(data['bedrooms']),
        int(data['age']),
        float(data['distance']),
        int(data['floor'])
    ]])
    prediction = model.predict(features)[0]
    return jsonify({'price': round(prediction, 2)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001, debug=True)
