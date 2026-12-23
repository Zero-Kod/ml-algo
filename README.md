# ML Algorithms from Scratch

> This project is inspired by Stanford's **CS229: Machine Learning** course.
> The dataset (`ds2_train.csv`, `ds2_valid.csv`) is also from CS229 and is not included here.

Simple implementations of a few machine learning algorithms using NumPy.

## Models

| Model | File | Training method |
|---|---|---|
| Logistic Regression | `models/logistic_regression.py` | Batch gradient descent |
| Gaussian Discriminant Analysis (shared covariance) | `models/gda_shared.py` | Closed-form solution |
| Linear Regression | `models/linear_regression.py` | Batch gradient descent |

All models inherit from `LinearModel` in `models/linear_model.py`.

## Structure

```
ml-algorithm/
├── data/
│   ├── ds2_train.csv
│   └── ds2_valid.csv
├── models/
│   ├── linear_model.py
│   ├── logistic_regression.py
│   ├── gda_shared.py
│   └── linear_regression.py
├── main.py          # train, predict and evaluate
├── util.py          # CSV loading
└── runner.py        # you create this
```

## How to run

1. Install the requirements:

   ```
   pip install numpy scipy
   ```

2. Create a `data/` folder in the project root. Get `ds2_train.csv` and `ds2_valid.csv` from the CS229 course materials and place them inside it.

3. Create a file named `runner.py` in the project root, next to `main.py`:

   ```python
   from main import main
   from models.gda_shared import GDAShared
   from models.logistic_regression import LogisticRegression

   TRAIN_PATH = "data/ds2_train.csv"
   EVAL_PATH = "data/ds2_valid.csv"

   if __name__ == "__main__":
       main(GDAShared, TRAIN_PATH, EVAL_PATH)
       main(LogisticRegression, TRAIN_PATH, EVAL_PATH)
   ```

4. From the project root, run:

   ```
   python runner.py
   ```

## Data format

CSV files with a header row. Feature columns start with `x`, and the label column `y` is last.

```
x_1,x_2,y
```

## Results on the validation set

| Model | Accuracy |
|---|---|
| Logistic Regression | 91% |
| GDA | 91% |

## Note on Linear Regression

It is not part of the runner. It needs a regression dataset, scaled features (or a smaller step size) and an error metric such as mean squared error.
