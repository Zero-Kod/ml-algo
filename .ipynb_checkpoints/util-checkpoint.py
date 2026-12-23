import csv
import numpy as np


def load_dataset(csv_path, label_col="y", add_intercept_column=False):
    """Load features and binary labels from a CSV file.

    Feature columns must begin with 'x'.
    The label column is named label_col and must be the last column.

    Returns:
        X: shape (m, n), or (m, n + 1) with the intercept column
        y: shape (m, 1)
    """

    with open(csv_path, "r", newline="", encoding="utf-8-sig") as file:
        # Read the header row and strip stray spaces from each name
        first_row = next(csv.reader(file), [])
        headers = []
        for h in first_row:
            headers.append(h.strip())

        # Positions of the feature columns
        feature_cols = [
            i for i, name in enumerate(headers)
            if name.startswith("x") and name != label_col
        ]

        if not feature_cols:
            raise ValueError("No feature columns beginning with 'x' found.")

        if headers.count(label_col) != 1:
            raise ValueError(
                f"Expected exactly one label column named '{label_col}'."
            )

        # The header is already consumed, so this reads only the data rows.
        # The label is the last column.
        data = np.loadtxt(
            file,
            delimiter=",",
            usecols=feature_cols + [len(headers) - 1],
            ndmin=2,
        )

    if data.shape[0] == 0:
        raise ValueError("CSV file has a header but no data rows.")

    X = data[:, :-1]
    y = data[:, -1].reshape(-1, 1)

    if add_intercept_column:
        intercept = np.ones((X.shape[0], 1))
        X = np.hstack((intercept, X))

    return X, y
