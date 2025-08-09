from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

# ...existing code...
scaler = joblib.load('model/scaler.pkl')
model = joblib.load('model/model.pkl')
# ...existing code...

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json(force=True)
    features = np.array(data['features']).reshape(1, -1)
    
    # Scale the features
    scaled_features = scaler.transform(features)
    
    # Make prediction
    prediction = model.predict(scaled_features)
    
    # Return the prediction as JSON
    return jsonify({'prediction': 'Malignant' if prediction[0] == 1 else 'Benign'})


# filepath: /Users/bhumijain/Desktop/Breast Cancer Detection/breast_cancer_project/breast_cancer_flask_app/src/app.py
if __name__ == '__main__':
    app.run(debug=True, port=5001)