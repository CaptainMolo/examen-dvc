import json
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    """
    The objective of this function is to evaluate the best regressor model.
    """
    root_dir = Path(__file__).resolve().parents[2]
    data_dir = root_dir / "data" / "processed_data"
    X_train = pd.read_csv(data_dir / "X_train_scaled.csv")
    X_test = pd.read_csv(data_dir / "X_test_scaled.csv")
    y_train = pd.read_csv(data_dir / "y_train.csv").squeeze()
    y_test = pd.read_csv(data_dir / "y_test.csv").squeeze()

    with (root_dir / "models" / "best_params.pkl").open("rb") as file:
        best_params = pickle.load(file)

    model = RandomForestRegressor(**best_params, random_state=42)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    pd.DataFrame({"y_true": y_test, "y_pred": predictions}).to_csv(
        root_dir / "data" / "predictions.csv", index=False
    )
    scores = {
        "mse": mean_squared_error(y_test, predictions),
        "mae": mean_absolute_error(y_test, predictions),
        "r2": r2_score(y_test, predictions),
    }
    with (root_dir / "metrics" / "scores.json").open("w") as file:
        json.dump(scores, file, indent=4)


if __name__ == "__main__":
    main()