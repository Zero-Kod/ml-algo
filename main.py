import numpy as np
import util

def main(model_class, train_path, eval_path, pred_path=None):

    # 1. Load training dataset
    X_train, y_train = util.load_dataset(train_path)

    # 2. Initialize and train model
    clf = model_class()
    clf.fit(X_train, y_train)

    # 3. Load evaluation dataset
    X_eval, y_eval = util.load_dataset(eval_path)

    # 4. Predict class labels for classfication
    y_pred = clf.predict(X_eval)

    # 5. Evaluate performance
    accuracy = np.mean(y_pred.flatten() == y_eval.flatten())

    print(f"\n{model_class.__name__} Evaluation")
    print("------------------------------")
    print(f"Accuracy: {accuracy:.4f}")

    # 6. Save predictions
    if pred_path is not None:
        np.savetxt(pred_path, y_pred, fmt="%d")

    return clf, y_eval, y_pred
