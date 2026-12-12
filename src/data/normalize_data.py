from pathlib import Path

import pandas as pd
from sklearn.preprocessing import StandardScaler


def main():
    """
    The objective of this function is to normalize the training and testing data using StandardScaler,
    and save the normalized data as CSV files in the processed_data directory.
    """
    root_dir = Path(__file__).resolve().parents[2]
    data_dir = root_dir / "data" / "processed_data"
    X_train = pd.read_csv(data_dir / "X_train.csv")
    X_test = pd.read_csv(data_dir / "X_test.csv")

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns
    )

    X_train_scaled.to_csv(data_dir / "X_train_scaled.csv", index=False)
    X_test_scaled.to_csv(data_dir / "X_test_scaled.csv", index=False)


if __name__ == "__main__":
    main()