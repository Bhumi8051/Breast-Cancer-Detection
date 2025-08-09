# Breast Cancer Detection Flask App

A web application for predicting breast cancer (malignant or benign) using a trained Logistic Regression model. The app uses a Flask backend and a simple HTML/CSS/JS frontend.

---

## Folder Structure

```
Breast Cancer Detection/
├── breast_cancer_project.ipynb
├── breast_cancer_project/
│   └── breast_cancer_flask_app/
│       └── src/
│           ├── app.py
│           ├── model/
│           │   ├── scaler.pkl
│           │   └── model.pkl
│           ├── templates/
│           │   └── index.html
│           └── static/
│               └── style.css
├── Breast_cancer_dataset.csv
```

---

## Features

- **/ route:** Serves the HTML frontend for inputting 30 breast cancer features.
- **/predict route:** Accepts JSON `{ "features": [...] }`, scales and predicts using the trained model, returns prediction as JSON.
- **Frontend:** Form for all 30 features, "Predict" button, result display.
- **Model:** Logistic Regression with StandardScaler, trained via GridSearchCV.

---

## Setup & Run Instructions

### 1. Install dependencies

Activate your virtual environment if you have one, then run:

```sh
pip install flask joblib numpy scikit-learn
```

### 2. Make sure model files exist

- `scaler.pkl` and `model.pkl` must be in `src/model/`.
- If missing, retrain and export them using your notebook.

### 3. Run the Flask app

Navigate to the `src` directory:

```sh
cd breast_cancer_project/breast_cancer_flask_app/src
python3 app.py
```

### 4. Access the app

Open your browser and go to:

```
http://127.0.0.1:5001/
```

---

## Usage

1. Enter all 30 feature values in the form (feature names are placeholders).
2. Click "Predict".
3. The app will display "Malignant" or "Benign" based on your input.

---

## Notes

- Make sure the order of features in the frontend matches the order used for training.
- If you see version warnings for scikit-learn, upgrade with `pip install --upgrade scikit-learn`.
- For production, use a proper WSGI server (not Flask's built-in server).

---

## License

This project is for educational purposes only.
Not intended for real medical diagnosis.
