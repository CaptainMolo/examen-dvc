import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor


def main():
    """
    Train a regressor using the best parameters and save the trained model.
    """
    root_dir = Path(__file__).resolve().parents[2]
    data_dir = root_dir / "data" / "processed_data"
    X_train = pd.read_csv(data_dir / "X_train_scaled.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv").squeeze()

    with (root_dir / "models" / "best_params.pkl").open("rb") as file:
        best_params = pickle.load(file)

    model = RandomForestRegressor(**best_params, random_state=42)
    model.fit(X_train, y_train)

    with (root_dir / "models" / "trained_model.pkl").open("wb") as file:
        pickle.dump(model, file)


if __name__ == "__main__":
    main()
