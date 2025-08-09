# Breast Cancer Detection Flask App

This project is a Flask web application for predicting breast cancer based on user input features. It utilizes a Logistic Regression model trained on a breast cancer dataset. The application includes a training script to save the fitted scaler and model, a Flask backend for handling predictions, and a simple HTML frontend for user interaction.

## Project Structure

```
breast_cancer_flask_app
├── src
│   ├── train.py          # Script to train the model and save scaler and model
│   ├── app.py            # Flask backend for serving the application
│   ├── model
│   │   ├── scaler.pkl    # Saved fitted scaler for preprocessing
│   │   └── model.pkl     # Saved trained Logistic Regression model
│   ├── templates
│   │   └── index.html    # HTML frontend for user input
│   └── static
│       └── style.css     # CSS styles for the frontend
├── requirements.txt      # List of dependencies
└── README.md             # Project documentation
```

## Setup Instructions

1. **Install dependencies:**
   - Create a virtual environment (optional but recommended):
     ```
     python -m venv venv
     source venv/bin/activate  # On Windows use `venv\Scripts\activate`
     ```
   - Install the required packages:
     ```
     pip install -r requirements.txt
     ```

2. **Run the app:**
   ```
   python src/app.py
   ```

3. **Access the app in a browser:**
   - Open your web browser and go to `http://127.0.0.1:5000/`.

## Usage

- Input the 30 features from the breast cancer dataset into the form provided on the frontend.
- Click the "Predict" button to submit the data.
- The application will return a prediction indicating whether the tumor is benign or malignant.

**Note:** Ensure that the order of features in the frontend matches the exact order of features in the trained dataset for accurate predictions.