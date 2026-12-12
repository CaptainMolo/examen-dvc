from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def main():
    """
    The objective of this function is to split the raw data into training and testing sets, 
    and save them as CSV files in the processed_data directory.
    """
    root_dir = Path(__file__).resolve().parents[2]
    data = pd.read_csv(root_dir / "data" / "raw_data" / "raw.csv")

    data = data.drop(columns=["date"]) # The date column is dropped as it is not needed for the model training.

    X = data.drop(columns="silica_concentrate")
    y = data["silica_concentrate"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    output_dir = root_dir / "data" / "processed_data"
    X_train.to_csv(output_dir / "X_train.csv", index=False)
    X_test.to_csv(output_dir / "X_test.csv", index=False)
    y_train.to_csv(output_dir / "y_train.csv", index=False)
    y_test.to_csv(output_dir / "y_test.csv", index=False)


if __name__ == "__main__":
    main()
