import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV


def main():
    """
    The objective of this function is to run a gridsearch for the chosen regressor and save the best model.
    """
    root_dir = Path(__file__).resolve().parents[2]
    data_dir = root_dir / "data" / "processed_data"
    X_train = pd.read_csv(data_dir / "X_train_scaled.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv").squeeze()

    grid_search = GridSearchCV(
        RandomForestRegressor(random_state=42),
        {
            "n_estimators": [100, 200],
            "max_depth": [None, 10],
            "min_samples_split": [2, 5],
        },
        cv=5,
        n_jobs=-1,
    )
    grid_search.fit(X_train, y_train)

    with (root_dir / "models" / "best_params.pkl").open("wb") as file:
        pickle.dump(grid_search.best_params_, file)


if __name__ == "__main__":
    main()