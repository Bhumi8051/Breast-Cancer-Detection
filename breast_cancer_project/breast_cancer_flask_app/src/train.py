import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.preprocessing import StandardScaler
import joblib

# Load the dataset
df = pd.read_csv('Breast_cancer_dataset.csv')

# Separate the feature and target variables
columns_to_drop = ['id', 'diagnosis', 'Unnamed: 32']
X = df.drop(columns_to_drop, axis=1)
y = df['diagnosis']

# Convert categorical target variable to binary dummy variables
y_num = pd.get_dummies(y, dtype=int)
y_num = y_num.drop('B', axis=1).values.ravel()

# Initialize the scaler and scale the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Define the model and hyperparameter grid
lr_param_grid = {
    'C': [0.001, 0.01, 0.1, 1, 10, 100],
    'penalty': ['l1', 'l2'],
    'max_iter': [100, 200, 500, 1000]
}
lr = LogisticRegression(solver='liblinear')

# Perform GridSearchCV to find the best hyperparameters
lr_cv = GridSearchCV(lr, lr_param_grid, cv=5)
lr_cv.fit(X_scaled, y_num)

# Save the fitted scaler and model
joblib.dump(scaler, 'src/model/scaler.pkl')
joblib.dump(lr_cv.best_estimator_, 'src/model/model.pkl')