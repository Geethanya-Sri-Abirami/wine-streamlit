import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
import joblib


# Load dataset
data = load_wine()
X = data.data
y = data.target
feature_names = data.feature_names
target_names = data.target_names


# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# Build pipeline
pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA()),
    ('clf', RandomForestClassifier(random_state=42))
])


# Hyperparameter grid
param_grid = {
    'pca__n_components': [2, 5, 10],
    'clf__n_estimators': [50, 100],
    'clf__max_depth': [3, 5, None]
}


# GridSearchCV
grid = GridSearchCV(pipe, param_grid, cv=5, n_jobs=-1)
grid.fit(X_train, y_train)


print("Best parameters:", grid.best_params_)
print("Train Accuracy:", grid.score(X_train, y_train))
print("Test Accuracy:", grid.score(X_test, y_test))


# Save best model and target names
joblib.dump(grid.best_estimator_, 'wine_pipeline.pkl')
joblib.dump(target_names, 'wine_target_names.pkl')
joblib.dump(feature_names, 'wine_feature_names.pkl')
