import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

def run_search():
    # Load dataset
    data = load_breast_cancer()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    rf = RandomForestClassifier()

    # ------------- GRID SEARCH -------------
    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [5, 10, 15],
        'min_samples_split': [2, 5, 10]
    }

    start_grid = time.time()
    grid = GridSearchCV(rf, param_grid, cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)
    grid_time = time.time() - start_grid

    grid_pred = grid.best_estimator_.predict(X_test)
    grid_acc = accuracy_score(y_test, grid_pred)

    # ------------- RANDOM SEARCH -------------
    param_dist = {
        'n_estimators': np.arange(50, 200),
        'max_depth': np.arange(5, 20),
        'min_samples_split': np.arange(2, 20)
    }

    start_rand = time.time()
    rand = RandomizedSearchCV(
        rf, param_dist, n_iter=20, cv=3, n_jobs=-1, random_state=42
    )
    rand.fit(X_train, y_train)
    rand_time = time.time() - start_rand

    rand_pred = rand.best_estimator_.predict(X_test)
    rand_acc = accuracy_score(y_test, rand_pred)

    return {
        "grid_time": grid_time,
        "rand_time": rand_time,
        "grid_acc": grid_acc,
        "rand_acc": rand_acc
    }
